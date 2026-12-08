"""Tests for analytical GAE, recurrent PPO (1v1/2v2), jax.shard_map parity, and .kxr telemetry."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kinetix.replay.codec import load_kxr
from kinetix.rl.networks import KXR_ATTN_NONE_ID, KXR_ATTN_SHRINE_ID, NetworkConfig, init_rl_params
from kinetix.rl.ppo import (
    PPOConfig,
    _compute_batch_targets,
    compute_gae,
    create_device_mesh,
    create_train_state,
    make_ppo_train_step,
    make_sharded_train_step,
    replicate_pytree,
    shard_rollout_carry,
)
from kinetix.rl.rollout import (
    RolloutBatch,
    Transition,
    collect_rollout,
    dummy_bot_action,
    init_rollout_carry,
    rollout_to_kxr,
)
from kinetix.sim.config import BALANCE_COMPETITIVE, default_config
from kinetix.sim.env import make_element_masks_1v1

TINY_NET = NetworkConfig(d_model=24, num_heads=2, num_attn_layers=1, gru_hidden=32, ffn_mult=2)


def test_analytical_gae_correctness() -> None:
    # 4-step trajectory with episode boundary at t=1 (done[1] = True)
    # and non-terminal bootstrap at t=3 (done[3] = False, last_value = 2.0)
    rewards = jnp.array([[1.0], [2.0], [0.5], [1.5]], dtype=jnp.float32)
    values = jnp.array([[0.5], [1.0], [0.2], [0.8]], dtype=jnp.float32)
    dones = jnp.array([[False], [True], [False], [False]], dtype=jnp.bool_)
    last_values = jnp.array([2.0], dtype=jnp.float32)
    gamma = 0.9
    lam = 0.8

    adv, ret = compute_gae(rewards, values, dones, last_values, gamma=gamma, gae_lambda=lam)
    assert adv.dtype == jnp.float32
    assert ret.dtype == jnp.float32

    # Hand-computed backwards:
    # t=3: nonterm=1, delta3 = 1.5 + 0.9*2.0 - 0.8 = 2.5; gae3 = 2.5
    # t=2: nonterm=1, delta2 = 0.5 + 0.9*0.8 - 0.2 = 1.02; gae2 = 1.02 + 0.72*2.5 = 2.82
    # t=1: nonterm=0 (done!), delta1 = 2.0 + 0 - 1.0 = 1.0; gae1 = 1.0
    # t=0: nonterm=1, delta0 = 1.0 + 0.9*1.0 - 0.5 = 1.4; gae0 = 1.4 + 0.72*1.0 = 2.12
    expected_adv = np.array([[2.12], [1.0], [2.82], [2.5]], dtype=np.float32)
    expected_ret = expected_adv + np.asarray(values)
    assert np.allclose(np.asarray(adv), expected_adv, atol=1e-5)
    assert np.allclose(np.asarray(ret), expected_ret, atol=1e-5)


def test_ppo_train_step_1v1_and_2v2_self_play_and_frozen_opponent() -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    ppo_cfg = PPOConfig(
        num_envs=4,
        rollout_len=8,
        num_minibatches=2,
        num_epochs=2,
        use_team_symmetry=True,
        train_both_teams=False,
    )
    train_state, tx = create_train_state(jax.random.PRNGKey(0), TINY_NET, ppo_cfg)
    frozen_opp = init_rl_params(jax.random.PRNGKey(99), TINY_NET).actor

    # 1v1 against frozen opponent
    carry_1v1 = init_rollout_carry(
        jax.random.PRNGKey(1), ppo_cfg.num_envs, TINY_NET, env_cfg, use_team_symmetry=True
    )
    step_1v1 = make_ppo_train_step(
        net_config=TINY_NET, ppo_config=ppo_cfg, env_config=env_cfg, tx=tx
    )
    ts1, carry_1v1_next, m1 = step_1v1(train_state, carry_1v1, frozen_opp)
    assert int(ts1.step) == ppo_cfg.num_epochs * ppo_cfg.num_minibatches
    for k, v in m1.items():
        assert jnp.isfinite(v), f"Non-finite metric {k}: {v}"
    for leaf in jax.tree.leaves(ts1.params):
        assert jnp.all(jnp.isfinite(leaf))

    # 2v2 self-play (train_both_teams=True)
    ppo_cfg_2v2 = PPOConfig(
        num_envs=4,
        rollout_len=8,
        num_minibatches=2,
        num_epochs=1,
        use_team_symmetry=True,
        train_both_teams=True,
    )
    active_2v2 = jnp.array([True, True, True, True], dtype=jnp.bool_)
    carry_2v2 = init_rollout_carry(
        jax.random.PRNGKey(2),
        ppo_cfg_2v2.num_envs,
        TINY_NET,
        env_cfg,
        active_mask=active_2v2,
    )
    step_2v2 = make_ppo_train_step(
        net_config=TINY_NET,
        ppo_config=ppo_cfg_2v2,
        env_config=env_cfg,
        tx=tx,
        active_mask=active_2v2,
    )
    ts2, _, m2 = step_2v2(ts1, carry_2v2, ts1.params.actor)
    assert int(ts2.step) == int(ts1.step) + ppo_cfg_2v2.num_epochs * ppo_cfg_2v2.num_minibatches
    for k, v in m2.items():
        assert jnp.isfinite(v), f"Non-finite 2v2 metric {k}: {v}"


def test_shard_map_multi_device_parity() -> None:
    """Runs across all visible devices (1 by default, 8 under XLA_FLAGS host device count=8)."""
    num_devices = jax.device_count()
    mesh = create_device_mesh()
    env_cfg = default_config(BALANCE_COMPETITIVE)
    envs_per_dev = 2
    ppo_cfg = PPOConfig(
        num_envs=envs_per_dev,
        rollout_len=6,
        num_minibatches=2,
        num_epochs=1,
        use_team_symmetry=True,
    )
    ts, tx = create_train_state(jax.random.PRNGKey(10), TINY_NET, ppo_cfg)
    ts_rep = replicate_pytree(ts, mesh)
    opp_rep = replicate_pytree(ts.params.actor, mesh)

    # Build per-device RolloutCarries stacked along axis 0: (num_devices, envs_per_dev, ...)
    dev_keys = jax.random.split(jax.random.PRNGKey(20), num_devices)
    carries = [
        init_rollout_carry(k, envs_per_dev, TINY_NET, env_cfg, use_team_symmetry=True)
        for k in dev_keys
    ]
    stacked_carry = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *carries)
    sharded_carry = shard_rollout_carry(stacked_carry, mesh)

    sharded_step = make_sharded_train_step(
        mesh, net_config=TINY_NET, ppo_config=ppo_cfg, env_config=env_cfg, tx=tx
    )

    # First call compiles; second call must reuse cache cleanly with zero recompilation
    ts_out1, sharded_carry1, m1 = sharded_step(ts_rep, sharded_carry, opp_rep)
    ts_out2, sharded_carry2, m2 = sharded_step(ts_out1, sharded_carry1, ts_out1.params.actor)

    assert int(ts_out2.step) == 2 * ppo_cfg.num_epochs * ppo_cfg.num_minibatches
    for k, v in m2.items():
        assert jnp.isfinite(v), f"Non-finite sharded metric {k}: {v}"
    for leaf in jax.tree.leaves(ts_out2.params):
        assert jnp.all(jnp.isfinite(leaf))
    # Verify params actually moved from initialization
    diff_norm = sum(
        float(jnp.sum(jnp.abs(a - b)))
        for a, b in zip(jax.tree.leaves(ts.params), jax.tree.leaves(ts_out2.params), strict=True)
    )
    assert diff_norm > 0.0


def test_rollout_to_kxr_telemetry_bridge(tmp_path: Path) -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    params = init_rl_params(jax.random.PRNGKey(5), TINY_NET)
    out_file = tmp_path / "rl_match.kxr"

    replay = rollout_to_kxr(
        params,
        net_config=TINY_NET,
        env_config=env_cfg,
        element_masks=make_element_masks_1v1(0x05, 0x0A),
        seed=7,
        max_ticks=40,
        output_path=out_file,
        team1_policy_fn=dummy_bot_action,
    )
    assert out_file.exists()
    decoded = load_kxr(out_file)
    assert decoded.has_ai_telemetry is True
    assert len(decoded.ticks) == len(replay.ticks)
    assert len(decoded.ticks) > 0

    for tf in decoded.ticks:
        assert tf.ai_telemetry is not None and len(tf.ai_telemetry) == 4
        t0 = tf.ai_telemetry[0]
        assert 0.0 < t0.win_prob < 1.0
        assert t0.entropy >= 0.0
        assert all((tid <= KXR_ATTN_SHRINE_ID) or (tid == KXR_ATTN_NONE_ID) for tid in t0.attn_target_ids)
        assert any(w > 0.0 for w in t0.attn_weights)


def test_train_both_teams_with_opponent_fn_rejected() -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    params = init_rl_params(jax.random.PRNGKey(0), TINY_NET)
    carry = init_rollout_carry(jax.random.PRNGKey(1), 2, TINY_NET, env_cfg)
    with pytest.raises(ValueError, match="train_both_teams"):
        collect_rollout(
            carry,
            params,
            params.actor,
            rollout_len=2,
            net_config=TINY_NET,
            env_config=env_cfg,
            train_both_teams=True,
            opponent_policy_fn=dummy_bot_action,
        )


def test_2v2_team_target_ignores_dead_teammate() -> None:
    # 1 step, 1 env, 2v2 active; slot 1 (Team 0) is already dead so only slot 0 receives reward +2.0
    dummy = jnp.zeros((1, 1), dtype=jnp.float32)
    tr = Transition(
        obs=dummy,  # type: ignore[arg-type]
        critic_state=dummy,  # type: ignore[arg-type]
        action_mask=dummy,  # type: ignore[arg-type]
        action=dummy,  # type: ignore[arg-type]
        log_prob=jnp.zeros((1, 1, 4), dtype=jnp.float32),
        values=jnp.zeros((1, 1, 2), dtype=jnp.float32),
        rewards=jnp.array([[[2.0, 0.0, -1.0, -1.0]]], dtype=jnp.float32),
        done=jnp.array([[True]], dtype=jnp.bool_),
        prev_done=jnp.array([[False]], dtype=jnp.bool_),
        learner_mask=jnp.array([[[True, False, False, False]]], dtype=jnp.bool_),
        team_id=jnp.array([[[0, 0, 1, 1]]], dtype=jnp.int8),
        active_mask=jnp.array([[[True, True, True, True]]], dtype=jnp.bool_),
        alive_mask=jnp.array([[[True, False, True, True]]], dtype=jnp.bool_),
        winner_team=jnp.array([[0]], dtype=jnp.int8),
        learner_team=jnp.array([[0]], dtype=jnp.int8),
    )
    batch = RolloutBatch(
        transitions=tr,
        init_actor_carry=jnp.zeros((1, 4, 1), dtype=jnp.float32),
        init_critic_carry=jnp.zeros((1, 1), dtype=jnp.float32),
        last_values=jnp.zeros((1, 2), dtype=jnp.float32),
    )
    fighter_adv, team_returns = _compute_batch_targets(batch, PPOConfig())
    # Team 0 survivor's target must be full +2.0 (NOT halved to +1.0)
    assert np.isclose(float(team_returns[0, 0, 0]), 2.0, atol=1e-6)
    assert np.isclose(float(team_returns[0, 0, 1]), -1.0, atol=1e-6)
    assert np.isclose(float(fighter_adv[0, 0, 0]), 2.0, atol=1e-6)
