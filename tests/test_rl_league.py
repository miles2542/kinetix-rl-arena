"""Tests for HBM Coalesced PFSP/Exploiter League Engine and Loadout Curriculum."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kinetix.rl.league import (
    SLOT_ROLE_EXPLOITER,
    SLOT_ROLE_PFSP,
    LeagueConfig,
    LeaguePool,
    allocate_opponent_blocks,
    collect_league_rollout,
    compute_loadout_sampling_probs,
    compute_opponent_loadout_probs,
    compute_pfsp_probs,
    gather_block_opponent_params,
    init_league_pool,
    insert_pool_snapshot,
    make_sharded_block_reset,
    make_sharded_league_train_step,
    reset_switched_blocks,
    reset_switched_blocks_sharded,
    sample_league_element_masks,
    stack_actor_params,
    update_loadout_winrates,
    update_pool_winrates,
)
from kinetix.rl.networks import NetworkConfig, init_rl_params
from kinetix.rl.ppo import (
    PPOConfig,
    create_device_mesh,
    create_train_state,
    replicate_pytree,
    shard_rollout_carry,
)
from kinetix.rl.rollout import collect_rollout, init_rollout_carry
from kinetix.sim.config import BALANCE_COMPETITIVE, bool4_to_mask_int, default_config

TINY_NET = NetworkConfig(d_model=24, num_heads=2, num_attn_layers=1, gru_hidden=32, ffn_mult=2)


def test_stack_actor_params_and_init_pool() -> None:
    p0 = init_rl_params(jax.random.PRNGKey(0), TINY_NET).actor
    p1 = init_rl_params(jax.random.PRNGKey(1), TINY_NET).actor

    with pytest.raises(ValueError, match="empty"):
        stack_actor_params([], pool_size=4)

    stacked = stack_actor_params([p0, p1], pool_size=4)
    for leaf, l0, l1 in zip(
        jax.tree.leaves(stacked), jax.tree.leaves(p0), jax.tree.leaves(p1), strict=True
    ):
        assert leaf.shape == (4,) + l0.shape
        assert np.allclose(np.asarray(leaf[0]), np.asarray(l0))
        assert np.allclose(np.asarray(leaf[1]), np.asarray(l1))
        assert np.allclose(np.asarray(leaf[2]), np.asarray(l1))
        assert np.allclose(np.asarray(leaf[3]), np.asarray(l1))

    truncated = stack_actor_params([p0, p1, p0], pool_size=2)
    for leaf in jax.tree.leaves(truncated):
        assert leaf.shape[0] == 2

    pool = init_league_pool(p0, pool_size=4, initial_id="seed_0")
    assert pool.win_rates.shape == (4,)
    assert pool.slot_roles.shape == (4,)
    assert list(pool.valid_mask) == [True, False, False, False]
    assert pool.snapshot_ids[0] == "seed_0"
    assert len(pool.snapshot_ids) == 4


def test_pfsp_probs_properties() -> None:
    win_rates = np.array([0.8, 0.2, 0.5, 0.9], dtype=np.float32)
    valid_mask = np.array([True, True, True, False], dtype=bool)

    probs = compute_pfsp_probs(win_rates, valid_mask, p=2.0, weighting="hard")
    assert np.isclose(np.sum(probs), 1.0, atol=1e-7)
    assert probs[3] == 0.0
    assert probs[1] > probs[2] > probs[0] > 0.0
    assert np.all(np.isfinite(probs))

    # Edge cases: all-zero and all-one win rates without NaNs
    for wr in (np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)):
        p_edge = compute_pfsp_probs(wr, valid_mask, p=2.0, weighting="hard")
        assert np.all(np.isfinite(p_edge))
        assert np.isclose(np.sum(p_edge), 1.0, atol=1e-7)
        assert p_edge[3] == 0.0
        assert np.allclose(p_edge[:3], 1.0 / 3.0, atol=1e-5)

    # Variance weighting peaks at w=0.5
    p_var = compute_pfsp_probs(
        np.array([0.05, 0.5, 0.95, 0.5], dtype=np.float32),
        valid_mask,
        p=2.0,
        weighting="variance",
    )
    assert np.isclose(np.sum(p_var), 1.0, atol=1e-7)
    assert p_var[1] > p_var[0] and p_var[1] > p_var[2]
    assert p_var[3] == 0.0


def test_block_allocation_modes_and_ema_update() -> None:
    p0 = init_rl_params(jax.random.PRNGKey(0), TINY_NET).actor
    pool = init_league_pool(p0, pool_size=16, initial_id="main_0")
    rng = np.random.default_rng(123)

    # Joint mode without exploiters yet: 4 self-play, 12 non-self-play (all falling back to slot 0)
    cfg_joint = LeagueConfig(pool_size=16, mode="joint")
    slots, sp_mask = allocate_opponent_blocks(pool, cfg_joint, rng=rng)
    assert slots.shape == (16,) and slots.dtype == np.int32
    assert sp_mask.shape == (16,) and sp_mask.dtype == bool
    assert int(np.sum(sp_mask)) == 4
    assert np.all(sp_mask[:4])
    assert np.all(~sp_mask[4:])
    assert np.all(slots[4:] == 0)

    # Add historical PFSP slots (1, 2) and exploiter slots (3, 4)
    roles = np.full((16,), SLOT_ROLE_PFSP, dtype=np.int32)
    roles[3:5] = SLOT_ROLE_EXPLOITER
    valid = np.zeros((16,), dtype=bool)
    valid[:5] = True
    wr = np.full((16,), 0.5, dtype=np.float32)
    wr[1] = 0.1  # hard historical
    pool_mixed = LeaguePool(
        actor_params=pool.actor_params,
        win_rates=wr,
        slot_roles=roles,
        valid_mask=valid,
        snapshot_ids=pool.snapshot_ids,
    )
    slots_m, sp_m = allocate_opponent_blocks(pool_mixed, cfg_joint, rng=rng)
    assert int(np.sum(sp_m)) == 4
    assert np.all(np.isin(slots_m[4:13], [0, 1, 2]))
    assert np.all(np.isin(slots_m[13:16], [3, 4]))

    # Exploiter mode: all K blocks target slot 0 with self_play_mask all False
    cfg_exp = LeagueConfig(pool_size=16, mode="exploiter")
    slots_e, sp_e = allocate_opponent_blocks(pool_mixed, cfg_exp, rng=rng)
    assert np.all(slots_e == 0)
    assert np.all(~sp_e)

    # Gather check
    gathered = gather_block_opponent_params(pool_mixed.actor_params, slots_m)
    for leaf in jax.tree.leaves(gathered):
        assert leaf.shape[0] == 16

    # EMA update immutability & accuracy
    b_slots = np.array([0, 1, 1, 2], dtype=np.int32)
    b_wins = np.array([1.0, 2.0, 2.0, 0.0], dtype=np.float32)
    b_eps = np.array([2.0, 4.0, 0.0, 0.0], dtype=np.float32)
    wr_before = pool_mixed.win_rates.copy()
    updated_pool = update_pool_winrates(pool_mixed, b_slots, b_wins, b_eps, ema_decay=0.9)
    assert np.allclose(pool_mixed.win_rates, wr_before)  # input untouched
    # Slot 0: 0.9 * 0.5 + 0.1 * (1/2) = 0.5
    assert np.isclose(updated_pool.win_rates[0], 0.5, atol=1e-6)
    # Slot 1: 0.9 * 0.1 + 0.1 * (4/4) = 0.19
    assert np.isclose(updated_pool.win_rates[1], 0.19, atol=1e-6)
    # Slot 2: 0 episodes -> unchanged (0.5)
    assert np.isclose(updated_pool.win_rates[2], 0.5, atol=1e-6)


def test_loadout_distributions_and_sampling() -> None:
    # Stage 1 specialist: Fire+Earth = mask 5 (0b0101), opponent all_single = {1, 2, 4, 8}
    cfg_spec = LeagueConfig(mode="specialist", specialist_mask=5, specialist_opponent_mode="all_single")
    l_probs = compute_loadout_sampling_probs(
        mode=cfg_spec.mode, specialist_mask=cfg_spec.specialist_mask
    )
    o_probs = compute_opponent_loadout_probs(cfg_spec)
    assert l_probs.shape == (15,) and np.isclose(float(jnp.sum(l_probs)), 1.0, atol=1e-6)
    assert float(l_probs[4]) == 1.0
    assert np.isclose(float(jnp.sum(o_probs)), 1.0, atol=1e-6)
    for idx in (0, 1, 3, 7):
        assert np.isclose(float(o_probs[idx]), 0.25, atol=1e-6)

    learner_team = jnp.array([0, 1, 0, 1], dtype=jnp.int8)
    masks = sample_league_element_masks(
        jax.random.PRNGKey(7),
        4,
        loadout_probs=l_probs,
        opponent_loadout_probs=o_probs,
        learner_team=learner_team,
    )
    assert masks.shape == (4, 4, 4) and masks.dtype == jnp.bool_
    mask_ints = np.asarray(bool4_to_mask_int(masks))
    for env_i in range(4):
        lt = int(learner_team[env_i])
        for slot_i in range(4):
            slot_team = 0 if slot_i < 2 else 1
            if slot_team == lt:
                assert mask_ints[env_i, slot_i] == 5
            else:
                assert mask_ints[env_i, slot_i] in {1, 2, 4, 8}

    # Stage 2 joint: inverse-winrate weighting shifts mass toward lower-winrate masks
    wr = np.full((15,), 0.5, dtype=np.float32)
    wr[0] = 0.1
    wr[14] = 0.9
    j_probs = compute_loadout_sampling_probs(wr, mode="joint", alpha=1.0)
    assert np.isclose(float(jnp.sum(j_probs)), 1.0, atol=1e-6)
    assert float(j_probs[0]) > float(j_probs[1]) > float(j_probs[14])


def test_collect_league_rollout_numerical_equivalence() -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    learner_params = init_rl_params(jax.random.PRNGKey(0), TINY_NET)
    opp_params = init_rl_params(jax.random.PRNGKey(1), TINY_NET).actor

    num_envs = 8
    k_blocks = 4
    carry = init_rollout_carry(
        jax.random.PRNGKey(42), num_envs, TINY_NET, env_cfg, use_team_symmetry=False
    )

    _, ref_batch = collect_rollout(
        carry,
        learner_params,
        opp_params,
        rollout_len=4,
        net_config=TINY_NET,
        env_config=env_cfg,
        use_team_symmetry=False,
    )

    block_opp_params = stack_actor_params([opp_params], k_blocks)
    sp_mask = jnp.zeros((k_blocks,), dtype=jnp.bool_)
    loadout_probs = compute_loadout_sampling_probs(mode="joint")

    _, league_batch, league_metrics = collect_league_rollout(
        carry,
        learner_params,
        block_opp_params,
        sp_mask,
        loadout_probs,
        rollout_len=4,
        net_config=TINY_NET,
        env_config=env_cfg,
        use_team_symmetry=False,
    )

    # At tick 0, obs, critic_state, values, learner log_probs, and learner actions match bit-for-bit
    assert np.allclose(
        np.asarray(league_batch.transitions.obs.self_features[0]),
        np.asarray(ref_batch.transitions.obs.self_features[0]),
        atol=1e-6,
    )
    assert np.allclose(
        np.asarray(league_batch.transitions.values[0]),
        np.asarray(ref_batch.transitions.values[0]),
        atol=1e-6,
    )
    assert np.allclose(
        np.asarray(league_batch.transitions.log_prob[0]),
        np.asarray(ref_batch.transitions.log_prob[0]),
        atol=1e-6,
    )
    assert league_metrics["block_wins"].shape == (k_blocks,)
    assert league_metrics["block_episodes"].shape == (k_blocks,)
    assert jnp.all(jnp.isfinite(league_batch.transitions.rewards))

    # Self-play mask=True must override garbage block_opp_params with live learner weights
    zero_opp = jax.tree.map(jnp.zeros_like, block_opp_params)
    sp_all = jnp.ones((k_blocks,), dtype=jnp.bool_)
    _, sp_batch, _ = collect_league_rollout(
        carry,
        learner_params,
        zero_opp,
        sp_all,
        loadout_probs,
        rollout_len=2,
        net_config=TINY_NET,
        env_config=env_cfg,
        use_team_symmetry=False,
    )
    _, sp_ref_batch, _ = collect_league_rollout(
        carry,
        learner_params,
        stack_actor_params([learner_params.actor], k_blocks),
        jnp.zeros((k_blocks,), dtype=jnp.bool_),
        loadout_probs,
        rollout_len=2,
        net_config=TINY_NET,
        env_config=env_cfg,
        use_team_symmetry=False,
    )
    assert np.allclose(
        np.asarray(sp_batch.transitions.rewards),
        np.asarray(sp_ref_batch.transitions.rewards),
        atol=1e-6,
    )


def test_sharded_league_train_step_multi_device_and_zero_recompile() -> None:
    """Runs across all visible devices (1 by default, 8 under XLA_FLAGS host device count=8)."""
    num_devices = jax.device_count()
    mesh = create_device_mesh()
    env_cfg = default_config(BALANCE_COMPETITIVE)
    k_blocks = 4
    envs_per_dev = 8
    ppo_cfg = PPOConfig(
        num_envs=envs_per_dev,
        rollout_len=4,
        num_minibatches=2,
        num_epochs=1,
        use_team_symmetry=True,
    )

    ts, tx = create_train_state(jax.random.PRNGKey(10), TINY_NET, ppo_cfg)
    ts_rep = replicate_pytree(ts, mesh)

    dev_keys = jax.random.split(jax.random.PRNGKey(20), num_devices)
    carries = [
        init_rollout_carry(k, envs_per_dev, TINY_NET, env_cfg, use_team_symmetry=True)
        for k in dev_keys
    ]
    stacked_carry = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *carries)
    sharded_carry = shard_rollout_carry(stacked_carry, mesh)

    opp1 = init_rl_params(jax.random.PRNGKey(30), TINY_NET).actor
    opp2 = init_rl_params(jax.random.PRNGKey(31), TINY_NET).actor
    block_opp1 = replicate_pytree(stack_actor_params([opp1, opp2], k_blocks), mesh)
    block_opp2 = replicate_pytree(stack_actor_params([opp2, opp1], k_blocks), mesh)

    sp_mask1 = replicate_pytree(jnp.array([True, False, False, False], dtype=jnp.bool_), mesh)
    sp_mask2 = replicate_pytree(jnp.array([True, True, False, False], dtype=jnp.bool_), mesh)

    l_probs1 = replicate_pytree(compute_loadout_sampling_probs(mode="joint"), mesh)
    wr_skewed = np.linspace(0.1, 0.9, 15, dtype=np.float32)
    l_probs2 = replicate_pytree(compute_loadout_sampling_probs(wr_skewed, mode="joint"), mesh)

    sharded_step = make_sharded_league_train_step(
        mesh, net_config=TINY_NET, ppo_config=ppo_cfg, env_config=env_cfg, tx=tx
    )

    ts_out1, carry1, m1 = sharded_step(ts_rep, sharded_carry, block_opp1, sp_mask1, l_probs1)
    # Step 2 stabilizes steady-state carry dtypes (step() vs init_rollout_carry weak types)
    ts_out2, carry2, m2 = sharded_step(ts_out1, carry1, block_opp1, sp_mask1, l_probs1)
    cache_after_step2 = sharded_step._cache_size()

    # Step 3 changes block_opp_params, self_play_mask, and loadout_probs without recompiling
    ts_out3, carry3, m3 = sharded_step(ts_out2, carry2, block_opp2, sp_mask2, l_probs2)
    cache_after_step3 = sharded_step._cache_size()
    assert cache_after_step3 == cache_after_step2

    assert int(ts_out3.step) == 3 * ppo_cfg.num_epochs * ppo_cfg.num_minibatches
    assert m3["block_wins"].shape == (k_blocks,)
    assert m3["block_episodes"].shape == (k_blocks,)
    for k, v in m3.items():
        assert jnp.all(jnp.isfinite(v)), f"Non-finite sharded metric {k}: {v}"
    for leaf in jax.tree.leaves(ts_out3.params):
        assert jnp.all(jnp.isfinite(leaf))

    # Verify parameters are identical across all devices
    if num_devices > 1:
        for leaf in jax.tree.leaves(ts_out3.params):
            shards = [np.asarray(s.data) for s in leaf.addressable_shards]
            for s in shards[1:]:
                assert np.allclose(shards[0], s, atol=0.0)


def test_self_play_excluded_from_pool_winrates() -> None:
    p0 = init_rl_params(jax.random.PRNGKey(0), TINY_NET).actor
    p1 = init_rl_params(jax.random.PRNGKey(1), TINY_NET).actor
    p_last = init_rl_params(jax.random.PRNGKey(2), TINY_NET).actor
    stacked = stack_actor_params([p0, p1, p_last], pool_size=4)
    pool = LeaguePool(
        actor_params=stacked,
        win_rates=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        slot_roles=np.full((4,), SLOT_ROLE_PFSP, dtype=np.int32),
        valid_mask=np.array([True, True, False, False], dtype=bool),
        snapshot_ids=("s0", "s1", "pad2", "pad3"),
    )

    cfg = LeagueConfig(pool_size=4, self_play_frac=0.5, pfsp_frac=0.5, exploiter_frac=0.0, mode="joint")
    slots, sp_mask = allocate_opponent_blocks(pool, cfg, rng=np.random.default_rng(0))
    assert np.all(sp_mask[:2])
    assert np.all(slots[:2] == -1)
    assert np.all(slots[2:] >= 0)

    # gather_block_opponent_params must clamp -1 to slot 0, not index from the end
    gathered = gather_block_opponent_params(pool.actor_params, slots)
    for leaf_g, leaf_0 in zip(
        jax.tree.leaves(gathered), jax.tree.leaves(p0), strict=True
    ):
        assert np.allclose(np.asarray(leaf_g[0]), np.asarray(leaf_0))
        assert np.allclose(np.asarray(leaf_g[1]), np.asarray(leaf_0))

    # Self-play blocks (-1) with 100% win rate must NOT contaminate pool slot 0
    b_wins = np.array([10.0, 10.0, 0.0, 0.0], dtype=np.float32)
    b_eps = np.array([10.0, 10.0, 4.0, 0.0], dtype=np.float32)
    b_slots = np.array([-1, -1, 1, 0], dtype=np.int32)
    updated = update_pool_winrates(pool, b_slots, b_wins, b_eps, ema_decay=0.9)
    assert np.isclose(updated.win_rates[0], 0.5, atol=1e-6)
    assert np.isclose(updated.win_rates[1], 0.9 * 0.5 + 0.1 * 0.0, atol=1e-6)

    # Even if a caller passes slot index 0 alongside self_play_mask=True, slot 0 is untouched
    b_slots_legacy = np.array([0, 0, 1, 1], dtype=np.int32)
    b_sp = np.array([True, True, False, False], dtype=bool)
    updated2 = update_pool_winrates(
        pool, b_slots_legacy, b_wins, b_eps, self_play_mask=b_sp, ema_decay=0.9
    )
    assert np.isclose(updated2.win_rates[0], 0.5, atol=1e-6)
    assert np.isclose(updated2.win_rates[1], 0.9 * 0.5 + 0.1 * 0.0, atol=1e-6)


def test_reset_switched_blocks() -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    learner_params = init_rl_params(jax.random.PRNGKey(0), TINY_NET)
    opp_params = init_rl_params(jax.random.PRNGKey(1), TINY_NET).actor

    num_envs = 8
    k_blocks = 4  # 2 envs per block
    carry = init_rollout_carry(
        jax.random.PRNGKey(42), num_envs, TINY_NET, env_cfg, use_team_symmetry=True
    )
    block_opp_params = stack_actor_params([opp_params], k_blocks)
    sp_mask = jnp.zeros((k_blocks,), dtype=jnp.bool_)
    loadout_probs = compute_loadout_sampling_probs(mode="joint")

    # Advance three policy decisions (six physics ticks) so carries are non-zero
    carry_mid, _, _ = collect_league_rollout(
        carry,
        learner_params,
        block_opp_params,
        sp_mask,
        loadout_probs,
        rollout_len=3,
        net_config=TINY_NET,
        env_config=env_cfg,
        use_team_symmetry=True,
    )
    # Mark prev_done=True across all envs to verify reset clears it only on changed blocks
    carry_mid = carry_mid._replace(prev_done=jnp.ones((num_envs,), dtype=jnp.bool_))
    assert np.all(np.asarray(carry_mid.env_state.tick) == 6)
    assert np.any(np.asarray(carry_mid.opp_actor_carry) != 0.0)
    assert np.any(np.asarray(carry_mid.actor_carry) != 0.0)
    assert np.any(np.asarray(carry_mid.critic_carry) != 0.0)

    changed_blocks = jnp.array([True, False, True, False], dtype=jnp.bool_)
    reset_carry = reset_switched_blocks(
        carry_mid,
        changed_blocks,
        rng_key=jax.random.PRNGKey(99),
        env_config=env_cfg,
        loadout_probs=loadout_probs,
        use_team_symmetry=True,
    )

    changed_envs = np.array([True, True, False, False, True, True, False, False], dtype=bool)
    ticks = np.asarray(reset_carry.env_state.tick)
    assert np.all(ticks[changed_envs] == 0)
    assert np.all(ticks[~changed_envs] == 6)

    assert np.all(np.asarray(reset_carry.actor_carry)[changed_envs] == 0.0)
    assert np.all(np.asarray(reset_carry.opp_actor_carry)[changed_envs] == 0.0)
    assert np.all(np.asarray(reset_carry.critic_carry)[changed_envs] == 0.0)
    assert np.all(~np.asarray(reset_carry.prev_done)[changed_envs])

    # Unchanged blocks remain bit-for-bit untouched
    assert np.allclose(
        np.asarray(reset_carry.actor_carry)[~changed_envs],
        np.asarray(carry_mid.actor_carry)[~changed_envs],
        atol=0.0,
    )
    assert np.allclose(
        np.asarray(reset_carry.opp_actor_carry)[~changed_envs],
        np.asarray(carry_mid.opp_actor_carry)[~changed_envs],
        atol=0.0,
    )
    assert np.allclose(
        np.asarray(reset_carry.critic_carry)[~changed_envs],
        np.asarray(carry_mid.critic_carry)[~changed_envs],
        atol=0.0,
    )
    assert np.all(np.asarray(reset_carry.prev_done)[~changed_envs])
    assert np.array_equal(
        np.asarray(reset_carry.learner_team)[~changed_envs],
        np.asarray(carry_mid.learner_team)[~changed_envs],
    )

    # Sharded helper smoke check
    mesh = create_device_mesh()
    num_devices = jax.device_count()
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *([carry_mid] * num_devices))
    sharded = shard_rollout_carry(stacked, mesh)
    sharded_reset = reset_switched_blocks_sharded(
        sharded,
        changed_blocks,
        rng_key=jax.random.PRNGKey(101),
        env_config=env_cfg,
        loadout_probs=loadout_probs,
        use_team_symmetry=True,
    )
    assert np.all(np.asarray(sharded_reset.env_state.tick)[:, changed_envs] == 0)
    assert np.all(np.asarray(sharded_reset.env_state.tick)[:, ~changed_envs] == 6)
    assert np.all(np.asarray(sharded_reset.opp_actor_carry)[:, changed_envs] == 0.0)

    # JIT-compiled sharded block reset with decoupled num_blocks
    block_reset_fn = make_sharded_block_reset(
        mesh,
        env_config=env_cfg,
        use_team_symmetry=True,
    )
    l_probs_rep = replicate_pytree(loadout_probs, mesh)
    sharded_reset_jit = block_reset_fn(
        sharded,
        replicate_pytree(changed_blocks, mesh),
        replicate_pytree(jax.random.PRNGKey(102), mesh),
        l_probs_rep,
    )
    assert np.all(np.asarray(sharded_reset_jit.env_state.tick)[:, changed_envs] == 0)
    assert np.all(np.asarray(sharded_reset_jit.env_state.tick)[:, ~changed_envs] == 6)

    # Decoupled active_blocks < pool_size
    cfg_decoupled = LeagueConfig(pool_size=8, num_blocks=2, mode="joint")
    pool8 = init_league_pool(init_rl_params(jax.random.PRNGKey(5), TINY_NET).actor, pool_size=8)
    b_idx, sp_m = allocate_opponent_blocks(pool8, cfg_decoupled, np.random.default_rng(7))
    assert b_idx.shape == (2,)
    assert sp_m.shape == (2,)


@pytest.mark.parametrize("is_2v2", [False, True])
def test_collect_league_rollout_1v1_and_2v2_parity_and_zero_nans(is_2v2: bool) -> None:
    env_cfg = default_config(BALANCE_COMPETITIVE)
    learner_params = init_rl_params(jax.random.PRNGKey(0), TINY_NET)
    opp_params = init_rl_params(jax.random.PRNGKey(1), TINY_NET).actor
    active_mask = (
        jnp.array([True, True, True, True], dtype=jnp.bool_)
        if is_2v2
        else jnp.array([True, False, True, False], dtype=jnp.bool_)
    )

    num_envs = 4
    k_blocks = 2
    carry = init_rollout_carry(
        jax.random.PRNGKey(55),
        num_envs,
        TINY_NET,
        env_cfg,
        active_mask=active_mask,
        use_team_symmetry=True,
    )
    _, ref_batch = collect_rollout(
        carry,
        learner_params,
        opp_params,
        rollout_len=4,
        net_config=TINY_NET,
        env_config=env_cfg,
        active_mask=active_mask,
        use_team_symmetry=True,
    )

    block_opp_params = stack_actor_params([opp_params], k_blocks)
    sp_mask = jnp.zeros((k_blocks,), dtype=jnp.bool_)
    loadout_probs = compute_loadout_sampling_probs(mode="joint")
    _, league_batch, metrics = collect_league_rollout(
        carry,
        learner_params,
        block_opp_params,
        sp_mask,
        loadout_probs,
        rollout_len=4,
        net_config=TINY_NET,
        env_config=env_cfg,
        active_mask=active_mask,
        use_team_symmetry=True,
    )

    assert np.allclose(
        np.asarray(league_batch.transitions.log_prob[0]),
        np.asarray(ref_batch.transitions.log_prob[0]),
        atol=1e-6,
    )
    assert np.allclose(
        np.asarray(league_batch.transitions.values[0]),
        np.asarray(ref_batch.transitions.values[0]),
        atol=1e-6,
    )
    for leaf in jax.tree.leaves(league_batch):
        assert jnp.all(jnp.isfinite(leaf))
    for v in metrics.values():
        assert jnp.all(jnp.isfinite(v))
    assert metrics["loadout_wins"].shape == (15,)
    assert metrics["loadout_episodes"].shape == (15,)


def test_insert_pool_snapshot_preserves_anchors_and_evicts_oldest() -> None:
    p0 = init_rl_params(jax.random.PRNGKey(0), TINY_NET).actor
    p1 = init_rl_params(jax.random.PRNGKey(1), TINY_NET).actor
    p2 = init_rl_params(jax.random.PRNGKey(2), TINY_NET).actor
    p3 = init_rl_params(jax.random.PRNGKey(3), TINY_NET).actor

    pool = init_league_pool(p0, pool_size=3, initial_id="anchor_0", initial_is_anchor=True)
    pool = insert_pool_snapshot(pool, p1, "hist_1", is_anchor=False)
    pool = insert_pool_snapshot(pool, p2, "hist_2", is_anchor=False)
    assert list(pool.valid_mask) == [True, True, True]
    assert pool.snapshot_ids == ("anchor_0", "hist_1", "hist_2")

    # Full pool: must evict oldest non-anchor ("hist_1"), never "anchor_0"
    pool = insert_pool_snapshot(pool, p3, "hist_3", is_anchor=False)
    assert pool.snapshot_ids == ("anchor_0", "hist_3", "hist_2")
    assert bool(pool.anchor_mask[0]) is True

    # Next insertion evicts "hist_2", still preserving "anchor_0"
    pool = insert_pool_snapshot(pool, p1, "hist_4", is_anchor=False)
    assert pool.snapshot_ids == ("anchor_0", "hist_3", "hist_4")


def test_update_loadout_winrates_ema() -> None:
    wr = np.full((15,), 0.5, dtype=np.float32)
    wins = np.zeros((15,), dtype=np.float32)
    eps = np.zeros((15,), dtype=np.float32)
    wins[0] = 4.0
    eps[0] = 4.0
    wins[2] = 0.0
    eps[2] = 2.0
    updated = update_loadout_winrates(wr, wins, eps, ema_decay=0.9)
    assert np.isclose(updated[0], 0.55, atol=1e-6)
    assert np.isclose(updated[1], 0.5, atol=1e-6)
    assert np.isclose(updated[2], 0.45, atol=1e-6)
