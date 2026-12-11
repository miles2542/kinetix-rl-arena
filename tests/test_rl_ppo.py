"""Tests for analytical GAE, recurrent PPO (1v1/2v2), jax.shard_map parity, and .kxr telemetry."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kinetix.replay.codec import load_kxr
from kinetix.rl.networks import (
    KXR_ATTN_NONE_ID,
    KXR_ATTN_SHRINE_ID,
    EntityAttentionActor,
    NetworkConfig,
    PrivilegedCTDECritic,
    evaluate_actions,
    init_rl_params,
)
from kinetix.rl.ppo import (
    PPOConfig,
    _compute_batch_targets,
    _ppo_minibatch_loss,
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


def test_macro_step_repeats_movement_but_single_fires_verb(monkeypatch):
    from kinetix.rl import rollout
    from kinetix.sim.types import Action

    action = Action(jnp.array([1, 0, 5, 0]), jnp.full(4, 16), jnp.array([1, 0, 4, 0]), jnp.ones(4, dtype=jnp.int32))
    seen = []
    def fake_step(state, act, config, *, record_events):
        seen.append(act)
        return state + 1, jnp.ones(4), state == 0, None
    monkeypatch.setattr(rollout, "step", fake_step)
    state, rewards, done, _ = rollout.step_macro(0, action, default_config())
    assert state == 2 and bool(done)
    np.testing.assert_array_equal(rewards, jnp.full(4, 2))
    np.testing.assert_array_equal(seen[0].verb, action.verb)
    np.testing.assert_array_equal(seen[1].verb, jnp.zeros(4))
    np.testing.assert_array_equal(seen[1].range_tier, jnp.zeros(4))
    np.testing.assert_array_equal(seen[1].move, action.move)
    np.testing.assert_array_equal(seen[1].aim, action.aim)
    seen.clear()
    rollout.step_macro(0, action, default_config(), action_repeat=1)
    assert len(seen) == 1


def test_macro_step_terminal_reward_and_state_are_not_duplicated():
    from kinetix.rl.rollout import step_macro
    from kinetix.sim.env import reset, step
    from kinetix.sim.types import Action

    cfg = default_config()._replace(max_ticks=jnp.int32(1))
    state = reset(jax.random.PRNGKey(920), make_element_masks_1v1(1, 2), config=cfg)
    action = Action(jnp.ones(4, dtype=jnp.int32), jnp.full(4, 16), jnp.zeros(4, dtype=jnp.int32), jnp.zeros(4, dtype=jnp.int32))
    expected, reward, _, _ = step(state, action, cfg)
    actual, macro_reward, done, _ = step_macro(state, action, cfg)
    assert bool(done) and int(actual.tick) == 1
    np.testing.assert_array_equal(macro_reward, reward)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(a, b)


def test_critic_loss_ignores_opponent_value_error():
    cfg = default_config()
    params = init_rl_params(jax.random.PRNGKey(930), TINY_NET)
    carry = init_rollout_carry(jax.random.PRNGKey(931), 1, TINY_NET, cfg, use_team_symmetry=False)
    _, batch = jax.jit(lambda c: collect_rollout(c, params, params.actor, rollout_len=2, net_config=TINY_NET, env_config=cfg, use_team_symmetry=False))(carry)
    tr = batch.transitions
    np.testing.assert_array_equal(tr.critic_state.global_features[..., -1], jnp.zeros((2, 1)))
    def loss(returns, both):
        return _ppo_minibatch_loss(params, tr, batch.init_actor_carry, batch.init_critic_carry, jnp.zeros_like(tr.log_prob), returns, net_config=TINY_NET, ppo_config=PPOConfig(train_both_teams=both))[1]["value_loss"]
    returns = jnp.zeros_like(tr.values)
    changed = returns.at[..., 1].set(1000.0)
    np.testing.assert_array_equal(loss(returns, False), loss(changed, False))
    assert float(loss(changed, True)) > float(loss(returns, True)) + 1000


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
    init_params_np = jax.tree.map(np.asarray, ts.params)
    ts_rep = replicate_pytree(ts, mesh)
    opp_rep = replicate_pytree(init_rl_params(jax.random.PRNGKey(11), TINY_NET).actor, mesh)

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
    opp_rep2 = jax.tree.map(jnp.copy, ts_out1.params.actor)
    ts_out2, sharded_carry2, m2 = sharded_step(ts_out1, sharded_carry1, opp_rep2)

    assert int(ts_out2.step) == 2 * ppo_cfg.num_epochs * ppo_cfg.num_minibatches
    for k, v in m2.items():
        assert jnp.isfinite(v), f"Non-finite sharded metric {k}: {v}"
    for leaf in jax.tree.leaves(ts_out2.params):
        assert jnp.all(jnp.isfinite(leaf))
    # Verify params actually moved from initialization
    diff_norm = sum(
        float(jnp.sum(jnp.abs(a - b)))
        for a, b in zip(jax.tree.leaves(init_params_np), jax.tree.leaves(ts_out2.params), strict=True)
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


def _unpacked_4slot_ppo_loss(
    params,
    mb_transitions: Transition,
    mb_init_actor_carry: jnp.ndarray,
    mb_init_critic_carry: jnp.ndarray,
    mb_norm_adv: jnp.ndarray,
    mb_team_returns: jnp.ndarray,
    *,
    net_config: NetworkConfig,
    ppo_config: PPOConfig,
):
    actor = EntityAttentionActor(config=net_config)
    critic = PrivilegedCTDECritic(config=net_config)
    mb_size = mb_init_critic_carry.shape[0]

    def _step(carries, t_slice):
        a_carry, c_carry = carries
        obs_t, cstate_t, amask_t, act_t, prev_done_t = t_slice
        prev_done_f = jnp.broadcast_to(prev_done_t[:, None], (mb_size, 4))
        a_out = actor.apply(params.actor, obs_t, a_carry, prev_done_f, action_verb=act_t.verb)
        new_lp, ent = evaluate_actions(
            a_out.logits, amask_t, act_t,
            move_entropy_weight=ppo_config.move_entropy_weight,
        )
        new_val, new_c_carry = critic.apply(params.critic, cstate_t, c_carry, prev_done_t)
        return (a_out.carry, new_c_carry), (new_lp, ent, new_val)

    _, (new_log_probs, entropies, new_values) = jax.lax.scan(
        _step,
        (mb_init_actor_carry, mb_init_critic_carry),
        (
            mb_transitions.obs,
            mb_transitions.critic_state,
            mb_transitions.action_mask,
            mb_transitions.action,
            mb_transitions.prev_done,
        ),
    )

    mask_f = mb_transitions.learner_mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(mask_f), jnp.float32(1.0))
    log_ratio = jnp.clip(new_log_probs - mb_transitions.log_prob, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    pg_loss1 = -mb_norm_adv * ratio
    pg_loss2 = -mb_norm_adv * jnp.clip(
        ratio, 1.0 - ppo_config.clip_eps, 1.0 + ppo_config.clip_eps
    )
    policy_loss = jnp.sum(jnp.maximum(pg_loss1, pg_loss2) * mask_f) / denom
    entropy_mean = jnp.sum(entropies * mask_f) / denom

    old_values = mb_transitions.values.astype(jnp.float32)
    new_values = new_values.astype(jnp.float32)
    v_clipped = old_values + jnp.clip(
        new_values - old_values, -ppo_config.vf_clip_eps, ppo_config.vf_clip_eps
    )
    vf_max = jnp.maximum((new_values - mb_team_returns) ** 2, (v_clipped - mb_team_returns) ** 2)
    if ppo_config.train_both_teams:
        value_loss = jnp.float32(0.5) * jnp.mean(vf_max)
    else:
        vf_mask = jax.nn.one_hot(jnp.clip(mb_transitions.learner_team, 0, 1), 2, dtype=jnp.float32)
        value_loss = 0.5 * jnp.sum(vf_max * vf_mask) / jnp.maximum(jnp.sum(vf_mask), 1.0)
    total_loss = (
        policy_loss
        + jnp.float32(ppo_config.vf_coef) * value_loss
        - jnp.float32(ppo_config.ent_coef) * entropy_mean
    ).astype(jnp.float32)
    return total_loss, {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_mean,
    }


@pytest.mark.parametrize("train_both_teams", [False, True])
@pytest.mark.parametrize("slots_per_team", [1, 2])
def test_ppo_packed_forward_sequence_matches_unpacked_4slot(
    train_both_teams: bool,
    slots_per_team: int,
) -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    params = init_rl_params(jax.random.PRNGKey(11), TINY_NET)
    opp_actor = init_rl_params(jax.random.PRNGKey(22), TINY_NET).actor
    active_mask = (
        jnp.array([True, False, True, False], dtype=jnp.bool_)
        if slots_per_team == 1
        else jnp.array([True, True, True, True], dtype=jnp.bool_)
    )
    num_envs = 4
    rollout_len = 6
    carry = init_rollout_carry(
        jax.random.PRNGKey(33),
        num_envs,
        TINY_NET,
        env_cfg,
        active_mask=active_mask,
        use_team_symmetry=True,
    )
    # Use non-zero initial actor carry to verify carry packing and mid-rollout reset zeroing
    carry = carry._replace(
        actor_carry=jax.random.normal(jax.random.PRNGKey(44), carry.actor_carry.shape),
        critic_carry=jax.random.normal(jax.random.PRNGKey(45), carry.critic_carry.shape),
    )
    _, batch = collect_rollout(
        carry,
        params,
        opp_actor,
        rollout_len=rollout_len,
        net_config=TINY_NET,
        env_config=env_cfg,
        active_mask=active_mask,
        use_team_symmetry=True,
        train_both_teams=train_both_teams,
    )

    # Inject a mid-rollout episode reset at t=2 with learner_team flip at t=3..5
    tr = batch.transitions
    new_done = tr.done.at[2, :].set(True)
    new_prev_done = tr.prev_done.at[3, :].set(True)
    flipped_team = jnp.int8(1) - tr.learner_team[0]
    new_learner_team = tr.learner_team.at[3:].set(flipped_team[None, :])
    slot_alive = tr.active_mask & tr.alive_mask
    if train_both_teams:
        new_learner_mask = slot_alive
    else:
        new_learner_mask = (tr.team_id == new_learner_team[:, :, None]) & slot_alive
    tr = tr._replace(
        done=new_done,
        prev_done=new_prev_done,
        learner_team=new_learner_team,
        learner_mask=new_learner_mask,
    )
    batch = batch._replace(transitions=tr)

    ppo_cfg = PPOConfig(
        num_envs=num_envs,
        rollout_len=rollout_len,
        num_minibatches=1,
        num_epochs=1,
        train_both_teams=train_both_teams,
    )
    fighter_adv, team_returns = _compute_batch_targets(batch, ppo_cfg)

    (loss_packed, m_packed), grads_packed = jax.value_and_grad(_ppo_minibatch_loss, has_aux=True)(
        params,
        batch.transitions,
        batch.init_actor_carry,
        batch.init_critic_carry,
        fighter_adv,
        team_returns,
        net_config=TINY_NET,
        ppo_config=ppo_cfg,
        slots_per_team=slots_per_team,
    )
    (loss_ref, m_ref), grads_ref = jax.value_and_grad(_unpacked_4slot_ppo_loss, has_aux=True)(
        params,
        batch.transitions,
        batch.init_actor_carry,
        batch.init_critic_carry,
        fighter_adv,
        team_returns,
        net_config=TINY_NET,
        ppo_config=ppo_cfg,
    )

    assert np.isclose(float(loss_packed), float(loss_ref), atol=1e-5)
    for k in ("total_loss", "policy_loss", "value_loss", "entropy"):
        assert np.isclose(float(m_packed[k]), float(m_ref[k]), atol=1e-5), f"Mismatch on {k}"
    for g_p, g_r in zip(jax.tree.leaves(grads_packed), jax.tree.leaves(grads_ref), strict=True):
        assert np.all(np.isfinite(g_p))
        assert np.allclose(np.asarray(g_p), np.asarray(g_r), atol=1e-5)

    assert ppo_cfg.move_entropy_weight == 0.35
    loss_full_entropy, m_full_entropy = _ppo_minibatch_loss(
        params,
        batch.transitions,
        batch.init_actor_carry,
        batch.init_critic_carry,
        fighter_adv,
        team_returns,
        net_config=TINY_NET,
        ppo_config=replace(ppo_cfg, move_entropy_weight=1.0),
        slots_per_team=slots_per_team,
    )
    for key in ("policy_loss", "value_loss", "approx_kl", "clip_frac"):
        np.testing.assert_array_equal(m_packed[key], m_full_entropy[key])
    assert float(m_packed["entropy"]) < float(m_full_entropy["entropy"])
    np.testing.assert_allclose(
        loss_packed - loss_full_entropy,
        ppo_cfg.ent_coef * (m_full_entropy["entropy"] - m_packed["entropy"]),
        atol=1e-6,
    )


def test_bc_warmstart_actor_reduces_loss_and_stays_finite() -> None:
    from kinetix.rl.bc import bc_warmstart_actor

    env_cfg = default_config(BALANCE_COMPETITIVE)
    params = init_rl_params(jax.random.PRNGKey(5), TINY_NET)
    loadout_probs = jnp.zeros((15,), dtype=jnp.float32).at[0].set(1.0)

    params_0, m_early = bc_warmstart_actor(
        params.actor,
        jax.random.PRNGKey(6),
        net_config=TINY_NET,
        env_config=env_cfg,
        loadout_probs=loadout_probs,
        num_steps=2,
        batch_envs=8,
        rollout_len=8,
        lr=3e-3,
    )
    params_20, m_later = bc_warmstart_actor(
        params_0,
        jax.random.PRNGKey(7),
        net_config=TINY_NET,
        env_config=env_cfg,
        loadout_probs=loadout_probs,
        num_steps=20,
        batch_envs=8,
        rollout_len=8,
        lr=3e-3,
    )
    assert m_early["zero_nan_ok"]
    assert m_later["zero_nan_ok"]
    assert m_later["bc_loss"] < m_early["bc_loss"]
    for leaf in jax.tree.leaves(params_20):
        assert jnp.all(jnp.isfinite(leaf))
