"""Unit and property tests for EntityAttentionActor, PrivilegedCTDECritic, masking, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from kinetix.rl.checkpoint import (
    ARCH_VERSION,
    configure_jax_fp32,
    load_actor_weights,
    load_checkpoint,
    save_actor_weights,
    save_checkpoint,
)
from kinetix.rl.networks import (
    KXR_ATTN_NONE_ID,
    KXR_ATTN_SHRINE_ID,
    EntityAttentionActor,
    NetworkConfig,
    PolicyLogits,
    PrivilegedCTDECritic,
    _QueryCrossAttentionBlock,
    evaluate_actions,
    init_actor_carry,
    init_critic_carry,
    init_rl_params,
    masked_probs,
    sample_action,
)
from kinetix.sim.config import (
    BALANCE_COMPETITIVE,
    MAX_FIGHTERS,
    NUM_AIM,
    NUM_MOVE,
    NUM_RANGE_TIERS,
    NUM_VERBS,
    VERB_EARTH_2,
    VERB_FIRE_1,
    VERB_FIRE_3,
    VERB_IDLE,
    VERB_PRIMARY,
    default_config,
)
from kinetix.sim.env import make_element_masks_1v1, make_element_masks_2v2, reset
from kinetix.sim.obs import build_actor_observation, build_critic_state, get_action_mask
from kinetix.sim.types import Action, ActionMask

COMPACT_CFG = NetworkConfig(d_model=32, num_heads=4, num_attn_layers=2, gru_hidden=48, ffn_mult=2)


@pytest.mark.parametrize("verb,tier,aimed", [(0, 0, False), (2, 0, False), (12, 0, False), (14, 0, False), (1, 0, True), (4, 0, True), (14, 1, True)])
def test_aim_probability_and_entropy_gating(verb, tier, aimed):
    logits = PolicyLogits(jnp.zeros((1, 9)), jnp.zeros((1, NUM_AIM)), jnp.zeros((1, 16)), jnp.zeros((1, 4)))
    mask = ActionMask(*(jnp.ones_like(x, dtype=jnp.bool_) for x in logits))
    action = Action(jnp.array([0]), jnp.array([16]), jnp.array([verb]), jnp.array([tier]))
    lp, ent = evaluate_actions(logits, mask, action)
    single_aim = mask._replace(aim=jnp.arange(NUM_AIM)[None, :] == 16)
    base_lp, base_ent = evaluate_actions(logits, single_aim, action)
    expected = np.log(NUM_AIM) if aimed else 0.0
    np.testing.assert_allclose(lp - base_lp, -expected, atol=1e-6)
    np.testing.assert_allclose(ent - base_ent, expected, atol=1e-6)


@pytest.mark.parametrize("weight", [0.0, 0.35, 1.0])
def test_move_entropy_weight_preserves_joint_log_prob_and_other_heads(weight):
    logits = PolicyLogits(*(
        jnp.stack([jnp.linspace(-1.0, 1.0, n), jnp.linspace(0.5, -0.5, n)])
        for n in (NUM_MOVE, NUM_AIM, NUM_VERBS, NUM_RANGE_TIERS)
    ))
    mask = ActionMask(*(jnp.ones_like(x, dtype=jnp.bool_) for x in logits))
    # Include a masked move and a degenerate move head alongside the full other heads.
    mask = mask._replace(move=mask.move.at[0, -1].set(False).at[1, 1:].set(False))
    action = Action(jnp.array([1, 0]), jnp.array([5, 10]),
                    jnp.array([VERB_FIRE_1, VERB_EARTH_2]), jnp.array([2, 2]))
    base_lp, base_ent = evaluate_actions(logits, mask, action)
    lp, ent = evaluate_actions(logits, mask, action, move_entropy_weight=weight)
    move_probs = np.asarray(masked_probs(logits.move, mask.move))
    move_ent = -np.sum(move_probs * np.log(np.maximum(move_probs, 1e-30)), axis=-1)
    np.testing.assert_array_equal(lp, base_lp)
    np.testing.assert_allclose(ent, base_ent - (1.0 - weight) * move_ent, atol=1e-6)
    assert lp.dtype == ent.dtype == jnp.float32

    def entropy_loss(pl, w):
        return jnp.sum(evaluate_actions(pl, mask, action, move_entropy_weight=w)[1])

    base_grad = jax.grad(entropy_loss)(logits, 1.0)
    grad = jax.grad(entropy_loss)(logits, weight)
    for head, base_head in zip(grad, base_grad, strict=True):
        assert jnp.all(jnp.isfinite(head))
        assert jnp.any(base_head[0] != 0.0)
    np.testing.assert_allclose(grad.move, weight * base_grad.move, atol=1e-7)
    np.testing.assert_array_equal(grad.move[1], jnp.zeros(NUM_MOVE))
    for head in ("aim", "verb", "range_tier"):
        np.testing.assert_array_equal(getattr(grad, head), getattr(base_grad, head))

    def log_prob_loss(pl, w):
        return jnp.sum(evaluate_actions(pl, mask, action, move_entropy_weight=w)[0])

    lp_grad = jax.grad(log_prob_loss)(logits, weight)
    base_lp_grad = jax.grad(log_prob_loss)(logits, 1.0)
    for head, base_head in zip(lp_grad, base_lp_grad, strict=True):
        assert jnp.all(jnp.isfinite(head))
        np.testing.assert_array_equal(head, base_head)


def test_verb_conditioned_aim_sampling_and_idle_bias():
    assert ARCH_VERSION == 3
    params = init_rl_params(jax.random.PRNGKey(901), COMPACT_CFG)
    actor = EntityAttentionActor(config=COMPACT_CFG)
    bias = params.actor["params"]["head_verb"]["bias"]
    np.testing.assert_array_equal(bias, np.array([1.5] + [0.0] * 15))
    state = reset(jax.random.PRNGKey(902), make_element_masks_1v1(15, 15))
    obs = build_actor_observation(state, default_config())
    carry = init_actor_carry((4,), COMPACT_CFG)
    done = jnp.zeros(4, dtype=jnp.bool_)
    out = actor.apply(params.actor, obs, carry, done)
    action, lp, ent = sample_action(jax.random.PRNGKey(903), out.logits, get_action_mask(state), actor=actor, params=params.actor, policy_h=out.policy_h)
    conditioned = actor.apply(params.actor, obs, carry, done, action_verb=action.verb)
    expected_lp, expected_ent = evaluate_actions(conditioned.logits, get_action_mask(state), action)
    np.testing.assert_allclose(lp, expected_lp, atol=1e-6)
    np.testing.assert_allclose(ent, expected_ent, atol=1e-6)
    aim0 = actor.apply(params.actor, out.policy_h, jnp.zeros(4, dtype=jnp.int32), method=EntityAttentionActor.aim_for_verb)
    aim1 = actor.apply(params.actor, out.policy_h, jnp.ones(4, dtype=jnp.int32), method=EntityAttentionActor.aim_for_verb)
    assert not np.allclose(aim0, aim1)


def test_actor_critic_shapes_1v1_and_2v2_parity() -> None:
    configure_jax_fp32()
    cfg = NetworkConfig()  # Default production widths: d=128, heads=4, layers=2, gru=192
    params = init_rl_params(jax.random.PRNGKey(0), cfg)
    actor = EntityAttentionActor(config=cfg)
    critic = PrivilegedCTDECritic(config=cfg)

    env_cfg = default_config(BALANCE_COMPETITIVE)
    s1 = reset(jax.random.PRNGKey(1), make_element_masks_1v1(0x05, 0x0A), config=env_cfg)
    s2 = reset(
        jax.random.PRNGKey(2),
        make_element_masks_2v2(0x01, 0x02, 0x04, 0x08),
        active_mask=jnp.array([True, True, True, True]),
        config=env_cfg,
    )

    for state in (s1, s2):
        obs = build_actor_observation(state, env_cfg)
        cstate = build_critic_state(state, env_cfg)

        a_out = actor.apply(
            params.actor,
            obs,
            init_actor_carry((MAX_FIGHTERS,), cfg),
            jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
        )
        assert a_out.logits.move.shape == (4, NUM_MOVE)
        assert a_out.logits.aim.shape == (4, NUM_AIM)
        assert a_out.logits.verb.shape == (4, NUM_VERBS)
        assert a_out.logits.range_tier.shape == (4, NUM_RANGE_TIERS)
        assert a_out.carry.shape == (4, 192)
        assert a_out.top4_entity_ids.shape == (4, 4)
        assert a_out.top4_entity_ids.dtype == jnp.uint8
        assert a_out.top4_attention_weights.shape == (4, 4)
        assert a_out.logits.move.dtype == jnp.float32

        vals, c_carry = critic.apply(
            params.critic,
            cstate,
            init_critic_carry((), cfg),
            jnp.bool_(False),
        )
        assert vals.shape == (2,)
        assert vals.dtype == jnp.float32
        assert c_carry.shape == (128,)
        assert jnp.all(jnp.isfinite(vals))


def test_strict_zero_probability_on_invalid_masked_actions() -> None:
    logits = PolicyLogits(
        move=jnp.linspace(-2.0, 2.0, NUM_MOVE, dtype=jnp.float32)[None, :].repeat(4, axis=0),
        aim=jnp.linspace(-1.0, 1.0, NUM_AIM, dtype=jnp.float32)[None, :].repeat(4, axis=0),
        verb=jnp.linspace(-3.0, 3.0, NUM_VERBS, dtype=jnp.float32)[None, :].repeat(4, axis=0),
        range_tier=jnp.array([[1.0, 2.0, 3.0, 4.0]], dtype=jnp.float32).repeat(4, axis=0),
    )
    move_mask = jnp.zeros((4, NUM_MOVE), dtype=jnp.bool_).at[:, jnp.array([0, 2, 5])].set(True)
    aim_mask = jnp.zeros((4, NUM_AIM), dtype=jnp.bool_).at[:, jnp.array([10, 20, 30])].set(True)
    verb_mask = jnp.zeros((4, NUM_VERBS), dtype=jnp.bool_).at[:, jnp.array([VERB_IDLE, VERB_PRIMARY, VERB_FIRE_3])].set(True)
    rt_mask = jnp.zeros((4, NUM_RANGE_TIERS), dtype=jnp.bool_).at[:, jnp.array([0, 2])].set(True)
    mask = ActionMask(move=move_mask, aim=aim_mask, verb=verb_mask, range_tier=rt_mask)

    for head_logits, head_mask in (
        (logits.move, mask.move),
        (logits.aim, mask.aim),
        (logits.verb, mask.verb),
        (logits.range_tier, mask.range_tier),
    ):
        probs = masked_probs(head_logits, head_mask)
        assert jnp.all(probs[~head_mask] == 0.0)
        assert jnp.allclose(jnp.sum(probs, axis=-1), 1.0, atol=1e-6)

    # Sample 64 times and confirm zero invalid actions are ever drawn
    keys = jax.random.split(jax.random.PRNGKey(7), 64)
    actions, lps, ents = jax.vmap(lambda k: sample_action(k, logits, mask))(keys)
    assert jnp.all(mask.move[jnp.arange(4)[None, :], actions.move])
    assert jnp.all(mask.aim[jnp.arange(4)[None, :], actions.aim])
    assert jnp.all(mask.verb[jnp.arange(4)[None, :], actions.verb])
    assert jnp.all(mask.range_tier[jnp.arange(4)[None, :], actions.range_tier])
    assert jnp.all(jnp.isfinite(lps)) and jnp.all(jnp.isfinite(ents))


def test_conditional_range_tier_and_degenerate_head_gating() -> None:
    logits = PolicyLogits(
        move=jnp.zeros((2, NUM_MOVE), dtype=jnp.float32),
        aim=jnp.zeros((2, NUM_AIM), dtype=jnp.float32),
        verb=jnp.zeros((2, NUM_VERBS), dtype=jnp.float32),
        range_tier=jnp.array([[0.5, -0.3, 1.2, -0.8], [0.2, 0.9, -0.4, 0.1]], dtype=jnp.float32),
    )
    # Row 0: non-ground verb (VERB_FIRE_1); Row 1: ground-targeted verb (VERB_EARTH_2)
    mask = ActionMask(
        move=jnp.ones((2, NUM_MOVE), dtype=jnp.bool_),
        aim=jnp.ones((2, NUM_AIM), dtype=jnp.bool_),
        verb=jnp.ones((2, NUM_VERBS), dtype=jnp.bool_),
        range_tier=jnp.ones((2, NUM_RANGE_TIERS), dtype=jnp.bool_),
    )
    act = Action(
        move=jnp.array([1, 2], dtype=jnp.int32),
        aim=jnp.array([5, 10], dtype=jnp.int32),
        verb=jnp.array([VERB_FIRE_1, VERB_EARTH_2], dtype=jnp.int32),
        range_tier=jnp.array([2, 2], dtype=jnp.int32),
    )

    def lp_loss_fn(rt_logits: jnp.ndarray) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        pl = logits._replace(range_tier=rt_logits)
        lp, ent = evaluate_actions(pl, mask, act)
        return jnp.sum(lp), (lp, ent)

    (_, (lp_a, ent_a)), grad_rt_lp = jax.value_and_grad(lp_loss_fn, has_aux=True)(logits.range_tier)
    # Non-ground row 0 must have EXACT 0 log_prob gradient on range_tier logits
    assert jnp.all(grad_rt_lp[0] == 0.0)
    # Ground-targeted row 1 must have non-zero log_prob gradient
    assert jnp.any(grad_rt_lp[1] != 0.0)

    # Perturbing range_tier logits or sampled range_tier must not change row 0 lp
    act_alt = act._replace(range_tier=jnp.array([3, 2], dtype=jnp.int32))
    lp_b, _ = evaluate_actions(
        logits._replace(range_tier=logits.range_tier * 5.0), mask, act_alt
    )
    assert jnp.isclose(lp_a[0], lp_b[0], atol=0.0)

    # When verb mask has zero ground-targeted verbs (p_ground == 0), range_tier entropy is also 0
    no_ground_verb_mask = jnp.zeros((2, NUM_VERBS), dtype=jnp.bool_).at[:, VERB_FIRE_1].set(True)
    mask_no_ground = mask._replace(verb=no_ground_verb_mask)
    _, grad_rt_no_ground = jax.value_and_grad(
        lambda rt: jnp.sum(evaluate_actions(logits._replace(range_tier=rt), mask_no_ground, act)[1])
    )(logits.range_tier)
    assert jnp.all(grad_rt_no_ground == 0.0)

    # Verb logits must receive nonzero gradient from total_ent through p_ground * ungated_rt_ent.
    # At uniform verb logits, d(verb_ent)/d(verb_logits) == 0, isolating the p_ground gradient.
    def ent_wrt_verb(v_logits: jnp.ndarray) -> jnp.ndarray:
        pl = logits._replace(verb=v_logits)
        _, ent = evaluate_actions(pl, mask, act)
        return jnp.sum(ent)

    grad_verb = jax.grad(ent_wrt_verb)(logits.verb)
    assert jnp.all(jnp.isfinite(grad_verb))
    assert jnp.any(grad_verb[0] != 0.0)
    assert jnp.any(grad_verb[1] != 0.0)

    # Degenerate single-valid-option mask on all heads -> exact 0.0 log_prob and entropy
    degen_mask = ActionMask(
        move=jnp.eye(1, NUM_MOVE, dtype=jnp.bool_).repeat(2, axis=0),
        aim=jnp.eye(1, NUM_AIM, dtype=jnp.bool_).repeat(2, axis=0),
        verb=jnp.eye(1, NUM_VERBS, dtype=jnp.bool_).repeat(2, axis=0),
        range_tier=jnp.eye(1, NUM_RANGE_TIERS, dtype=jnp.bool_).repeat(2, axis=0),
    )
    zero_act = Action(
        move=jnp.zeros((2,), dtype=jnp.int32),
        aim=jnp.zeros((2,), dtype=jnp.int32),
        verb=jnp.zeros((2,), dtype=jnp.int32),
        range_tier=jnp.zeros((2,), dtype=jnp.int32),
    )
    d_lp, d_ent = evaluate_actions(logits, degen_mask, zero_act)
    assert jnp.all(d_lp == 0.0)
    assert jnp.all(d_ent == 0.0)


def test_gru_carry_reset_on_done() -> None:
    params = init_rl_params(jax.random.PRNGKey(3), COMPACT_CFG)
    actor = EntityAttentionActor(config=COMPACT_CFG)
    critic = PrivilegedCTDECritic(config=COMPACT_CFG)

    env_cfg = default_config()
    state = reset(jax.random.PRNGKey(4), make_element_masks_1v1(0x03, 0x0C), config=env_cfg)
    obs = build_actor_observation(state, env_cfg)
    cstate = build_critic_state(state, env_cfg)

    nonzero_a_carry = jnp.ones((MAX_FIGHTERS, COMPACT_CFG.gru_hidden), dtype=jnp.float32) * 3.7
    zero_a_carry = init_actor_carry((MAX_FIGHTERS,), COMPACT_CFG)
    out_reset = actor.apply(
        params.actor, obs, nonzero_a_carry, jnp.ones((MAX_FIGHTERS,), dtype=jnp.bool_)
    )
    out_zero = actor.apply(
        params.actor, obs, zero_a_carry, jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_)
    )
    assert jnp.allclose(out_reset.carry, out_zero.carry, atol=1e-6)
    assert jnp.allclose(out_reset.logits.verb, out_zero.logits.verb, atol=1e-6)

    nonzero_c_carry = jnp.ones((COMPACT_CFG.critic_gru_hidden,), dtype=jnp.float32) * -2.5
    zero_c_carry = init_critic_carry((), COMPACT_CFG)
    v_reset, c_reset = critic.apply(params.critic, cstate, nonzero_c_carry, jnp.bool_(True))
    v_zero, c_zero = critic.apply(params.critic, cstate, zero_c_carry, jnp.bool_(False))
    assert jnp.allclose(v_reset, v_zero, atol=1e-6)
    assert jnp.allclose(c_reset, c_zero, atol=1e-6)


def test_attention_telemetry_ids_and_zero_nan_grads() -> None:
    params = init_rl_params(jax.random.PRNGKey(11), COMPACT_CFG)
    actor = EntityAttentionActor(config=COMPACT_CFG)
    critic = PrivilegedCTDECritic(config=COMPACT_CFG)

    env_cfg = default_config()
    state = reset(jax.random.PRNGKey(12), make_element_masks_1v1(0x01, 0x04), config=env_cfg)
    obs = build_actor_observation(state, env_cfg)
    cstate = build_critic_state(state, env_cfg)
    amask = get_action_mask(state)

    a_out = actor.apply(
        params.actor,
        obs,
        init_actor_carry((MAX_FIGHTERS,), COMPACT_CFG),
        jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
    )
    ids = np.asarray(a_out.top4_entity_ids)
    weights = np.asarray(a_out.top4_attention_weights)
    # Valid IDs are 0..68 or 255
    assert np.all((ids <= KXR_ATTN_SHRINE_ID) | (ids == KXR_ATTN_NONE_ID))
    # Inactive fighter slots 1 and 3 must never be attended
    assert not np.any((ids == 1) | (ids == 3))
    # Weights are sorted descending and bounded in [0, 1]
    assert np.all((weights >= 0.0) & (weights <= 1.0))
    assert np.all(weights[:, :-1] >= weights[:, 1:] - 1e-6)

    # Zero-NaN gradient check for both Actor and Critic
    action, _, _ = sample_action(jax.random.PRNGKey(13), a_out.logits, amask)

    def combined_loss(p):
        ao = actor.apply(
            p.actor,
            obs,
            init_actor_carry((MAX_FIGHTERS,), COMPACT_CFG),
            jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
        )
        lp, ent = evaluate_actions(ao.logits, amask, action)
        vals, _ = critic.apply(p.critic, cstate, init_critic_carry((), COMPACT_CFG), jnp.bool_(False))
        return -jnp.mean(lp) - 0.01 * jnp.mean(ent) + jnp.mean((vals - 0.5) ** 2)

    loss_val, grads = jax.value_and_grad(combined_loss)(params)
    assert jnp.isfinite(loss_val)
    for leaf in jax.tree.leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    params = init_rl_params(jax.random.PRNGKey(21), COMPACT_CFG)
    tx = optax.adam(3e-4)
    opt_state = tx.init(params)

    ckpt_dir = tmp_path / "ckpt_step_10"
    save_checkpoint(
        ckpt_dir,
        params,
        opt_state=opt_state,
        step=10,
        metadata={"elo": 1525.5, "mode": "competitive"},
    )

    zero_params = jax.tree.map(jnp.zeros_like, params)
    zero_opt = jax.tree.map(jnp.zeros_like, opt_state)
    loaded = load_checkpoint(ckpt_dir, zero_params, target_opt_state=zero_opt)

    assert loaded.step == 10
    assert loaded.metadata == {"elo": 1525.5, "mode": "competitive"}
    for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(loaded.params), strict=True):
        assert a.dtype == b.dtype
        assert jnp.array_equal(a, b)
    for a, b in zip(jax.tree.leaves(opt_state), jax.tree.leaves(loaded.opt_state), strict=True):
        assert jnp.array_equal(a, b)

    # Standalone actor snapshot round-trip
    actor_path = tmp_path / "league_gen001.msgpack"
    save_actor_weights(actor_path, params.actor, metadata={"gen": 1})
    restored_actor = load_actor_weights(actor_path, jax.tree.map(jnp.zeros_like, params.actor))
    for a, b in zip(jax.tree.leaves(params.actor), jax.tree.leaves(restored_actor), strict=True):
        assert jnp.array_equal(a, b)

    # Incompatible or missing arch_version raises ValueError cleanly
    import json

    meta_file = ckpt_dir / "meta.json"
    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta_data["arch_version"] == ARCH_VERSION

    meta_data["arch_version"] = ARCH_VERSION - 1
    meta_file.write_text(json.dumps(meta_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible checkpoint arch_version"):
        load_checkpoint(ckpt_dir, zero_params)

    del meta_data["arch_version"]
    meta_file.write_text(json.dumps(meta_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible checkpoint arch_version"):
        load_checkpoint(ckpt_dir, zero_params)


def test_all_entities_masked_finite_and_kxr_none_ids() -> None:
    params = init_rl_params(jax.random.PRNGKey(31), COMPACT_CFG)
    actor = EntityAttentionActor(config=COMPACT_CFG)
    critic = PrivilegedCTDECritic(config=COMPACT_CFG)

    env_cfg = default_config()
    state = reset(jax.random.PRNGKey(32), make_element_masks_1v1(0x01, 0x04), config=env_cfg)
    obs = build_actor_observation(state, env_cfg)
    cstate = build_critic_state(state, env_cfg)

    # Mask out all optional entities (fighters, projectiles, zones, pillars)
    obs_empty = obs._replace(
        fighter_mask=jnp.zeros_like(obs.fighter_mask),
        projectile_mask=jnp.zeros_like(obs.projectile_mask),
        zone_mask=jnp.zeros_like(obs.zone_mask),
        pillar_mask=jnp.zeros_like(obs.pillar_mask),
    )
    cstate_empty = cstate._replace(
        fighter_mask=jnp.zeros_like(cstate.fighter_mask),
        projectile_mask=jnp.zeros_like(cstate.projectile_mask),
        zone_mask=jnp.zeros_like(cstate.zone_mask),
        pillar_mask=jnp.zeros_like(cstate.pillar_mask),
    )

    a_out = actor.apply(
        params.actor,
        obs_empty,
        init_actor_carry((MAX_FIGHTERS,), COMPACT_CFG),
        jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
    )
    for leaf in jax.tree.leaves(a_out.logits):
        assert leaf.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(leaf))
    assert jnp.all(jnp.isfinite(a_out.carry))
    assert jnp.all(jnp.isfinite(a_out.top4_attention_weights))

    # Only global/shrine (id 68) is active among the 69 entity slots, so slots 1..3 must be 255 / 0.0
    ids = np.asarray(a_out.top4_entity_ids)
    weights = np.asarray(a_out.top4_attention_weights)
    assert np.all((ids[:, 0] == KXR_ATTN_SHRINE_ID) | (ids[:, 0] == KXR_ATTN_NONE_ID))
    assert np.all(ids[:, 1:] == KXR_ATTN_NONE_ID)
    assert np.all(weights[:, 1:] == 0.0)

    vals, c_carry = critic.apply(
        params.critic,
        cstate_empty,
        init_critic_carry((), COMPACT_CFG),
        jnp.bool_(False),
    )
    assert vals.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(vals))
    assert jnp.all(jnp.isfinite(c_carry))

    # Direct all-False memory_mask guard on _QueryCrossAttentionBlock
    block = _QueryCrossAttentionBlock(
        d_model=COMPACT_CFG.d_model,
        d_kv=COMPACT_CFG.d_kv,
        num_heads=COMPACT_CFG.num_heads,
        ffn_mult=COMPACT_CFG.ffn_mult,
    )
    kv_head_dim = COMPACT_CFG.d_kv // COMPACT_CFG.num_heads
    q = jnp.ones((2, 1, COMPACT_CFG.d_model), dtype=jnp.float32)
    k = jnp.ones((2, COMPACT_CFG.num_heads, 8, kv_head_dim), dtype=jnp.float32)
    v = jnp.ones((2, COMPACT_CFG.num_heads, 8, kv_head_dim), dtype=jnp.float32)
    all_false_mask = jnp.zeros((2, 8), dtype=jnp.bool_)
    b_params = block.init(jax.random.PRNGKey(33), q, k, v, all_false_mask)
    uq, aw = block.apply(b_params, q, k, v, all_false_mask)
    assert uq.shape == (2, 1, COMPACT_CFG.d_model)
    assert aw.shape == (2, COMPACT_CFG.num_heads, 1, 8)
    assert jnp.all(jnp.isfinite(uq))
    assert jnp.all(jnp.isfinite(aw))


def test_forward_sequence_matches_scan_across_resets() -> None:
    cfg = COMPACT_CFG
    params = init_rl_params(jax.random.PRNGKey(41), cfg)
    actor = EntityAttentionActor(config=cfg)
    critic = PrivilegedCTDECritic(config=cfg)

    env_cfg = default_config()
    T, B = 6, 3
    states = jax.vmap(
        lambda k: reset(k, make_element_masks_1v1(0x03, 0x0C), config=env_cfg)
    )(jax.random.split(jax.random.PRNGKey(42), T * B))
    obs_flat = jax.vmap(build_actor_observation, in_axes=(0, None))(states, env_cfg)
    cstate_flat = jax.vmap(build_critic_state, in_axes=(0, None))(states, env_cfg)
    obs_seq = jax.tree.map(lambda x: x.reshape((T, B) + x.shape[1:]), obs_flat)
    cstate_seq = jax.tree.map(lambda x: x.reshape((T, B) + x.shape[1:]), cstate_flat)

    # Non-trivial reset patterns across time and batch
    k_rst_a, k_rst_c, k_ca, k_cc = jax.random.split(jax.random.PRNGKey(43), 4)
    rst_a = jax.random.bernoulli(k_rst_a, p=0.3, shape=(T, B, MAX_FIGHTERS))
    rst_c = jax.random.bernoulli(k_rst_c, p=0.3, shape=(T, B))
    init_ca = jax.random.normal(k_ca, (B, MAX_FIGHTERS, cfg.gru_hidden), dtype=jnp.float32)
    init_cc = jax.random.normal(k_cc, (B, cfg.critic_gru_hidden), dtype=jnp.float32)

    # Verify parameter PyTree initialized via forward_sequence matches __call__
    seq_actor_params = actor.init(jax.random.PRNGKey(41), obs_seq, init_ca, rst_a, method=EntityAttentionActor.forward_sequence)
    assert jax.tree.structure(seq_actor_params) == jax.tree.structure(params.actor)

    # Actor: scan(__call__) vs forward_sequence
    def _scan_actor(c, xs):
        o, r = xs
        out = actor.apply(params.actor, o, c, r)
        return out.carry, out

    _, scan_a_out = jax.lax.scan(_scan_actor, init_ca, (obs_seq, rst_a))
    seq_a_out = actor.apply(
        params.actor, obs_seq, init_ca, rst_a, method=EntityAttentionActor.forward_sequence
    )

    for a, b in zip(jax.tree.leaves(scan_a_out.logits), jax.tree.leaves(seq_a_out.logits), strict=True):
        assert jnp.max(jnp.abs(a - b)) < 1e-5
    assert jnp.max(jnp.abs(scan_a_out.carry - seq_a_out.carry)) < 1e-5
    assert jnp.array_equal(scan_a_out.top4_entity_ids, seq_a_out.top4_entity_ids)
    assert jnp.max(jnp.abs(scan_a_out.top4_attention_weights - seq_a_out.top4_attention_weights)) < 1e-5

    # Critic: scan(__call__) vs forward_sequence
    def _scan_critic(c, xs):
        cs, r = xs
        v, nc = critic.apply(params.critic, cs, c, r)
        return nc, (v, nc)

    _, (scan_v, scan_c_carry) = jax.lax.scan(_scan_critic, init_cc, (cstate_seq, rst_c))
    seq_v, seq_c_carry = critic.apply(
        params.critic, cstate_seq, init_cc, rst_c, method=PrivilegedCTDECritic.forward_sequence
    )
    assert jnp.max(jnp.abs(scan_v - seq_v)) < 1e-5
    assert jnp.max(jnp.abs(scan_c_carry - seq_c_carry)) < 1e-5


@pytest.mark.parametrize("compute_dtype", ["float32", "bfloat16", "float16"])
def test_compute_dtype_fp32_outputs_and_finite_grads(compute_dtype: str) -> None:
    cfg = NetworkConfig(
        d_model=32,
        num_heads=4,
        num_attn_layers=2,
        gru_hidden=48,
        ffn_mult=2,
        compute_dtype=compute_dtype,
    )
    params = init_rl_params(jax.random.PRNGKey(51), cfg)
    for leaf in jax.tree.leaves(params):
        assert leaf.dtype == jnp.float32

    actor = EntityAttentionActor(config=cfg)
    critic = PrivilegedCTDECritic(config=cfg)

    env_cfg = default_config()
    state = reset(jax.random.PRNGKey(52), make_element_masks_1v1(0x05, 0x0A), config=env_cfg)
    obs = build_actor_observation(state, env_cfg)
    cstate = build_critic_state(state, env_cfg)
    amask = get_action_mask(state)

    a_out = actor.apply(
        params.actor,
        obs,
        init_actor_carry((MAX_FIGHTERS,), cfg),
        jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
    )
    for leaf in jax.tree.leaves(a_out.logits):
        assert leaf.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(leaf))
    assert a_out.carry.dtype == jnp.float32
    assert a_out.top4_attention_weights.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(a_out.carry))
    assert jnp.all(jnp.isfinite(a_out.top4_attention_weights))

    action, _, _ = sample_action(jax.random.PRNGKey(53), a_out.logits, amask)

    def loss_fn(p):
        ao = actor.apply(
            p.actor,
            obs,
            init_actor_carry((MAX_FIGHTERS,), cfg),
            jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
        )
        lp, ent = evaluate_actions(ao.logits, amask, action)
        vals, c_carry = critic.apply(
            p.critic, cstate, init_critic_carry((), cfg), jnp.bool_(False)
        )
        assert vals.dtype == jnp.float32
        assert c_carry.dtype == jnp.float32
        return -jnp.mean(lp) - 0.01 * jnp.mean(ent) + jnp.mean((vals - 0.5) ** 2)

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    assert loss_val.dtype == jnp.float32
    assert jnp.isfinite(loss_val)
    for leaf in jax.tree.leaves(grads):
        assert leaf.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(leaf))


def test_invalid_compute_dtype_rejected() -> None:
    bad_cfg = NetworkConfig(compute_dtype="float64")
    with pytest.raises(ValueError, match="Unsupported compute_dtype"):
        init_rl_params(jax.random.PRNGKey(61), bad_cfg)


def test_mixed_precision_gradient_fidelity_1024_batch() -> None:
    """Verify FP32-accumulating bfloat16/float16 gradients match float32 within < 2% over 1024 samples."""
    configure_jax_fp32()
    base_cfg = NetworkConfig(
        d_model=32,
        d_ent=24,
        d_kv=32,
        num_heads=4,
        num_attn_layers=2,
        gru_hidden=48,
        ffn_mult=2,
        critic_d_model=32,
        critic_d_ent=16,
        critic_d_kv=32,
        critic_num_heads=4,
        critic_num_attn_layers=1,
        critic_gru_hidden=32,
        critic_ffn_mult=2,
        compute_dtype="float32",
    )
    params = init_rl_params(jax.random.PRNGKey(71), base_cfg)

    env_cfg = default_config()
    state = reset(jax.random.PRNGKey(72), make_element_masks_1v1(0x05, 0x0A), config=env_cfg)
    obs = build_actor_observation(state, env_cfg)
    cstate = build_critic_state(state, env_cfg)
    amask = get_action_mask(state)

    actor_f32 = EntityAttentionActor(config=base_cfg)
    a_out = actor_f32.apply(
        params.actor,
        obs,
        init_actor_carry((MAX_FIGHTERS,), base_cfg),
        jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
    )
    action, _, _ = sample_action(jax.random.PRNGKey(73), a_out.logits, amask)

    batch_size = 1024
    obs_batch = jax.tree.map(lambda x: jnp.repeat(x[None, ...], batch_size, axis=0), obs)
    cstate_batch = jax.tree.map(lambda x: jnp.repeat(x[None, ...], batch_size, axis=0), cstate)
    amask_batch = jax.tree.map(lambda x: jnp.repeat(x[None, ...], batch_size, axis=0), amask)
    action_batch = jax.tree.map(lambda x: jnp.repeat(x[None, ...], batch_size, axis=0), action)
    a_carry_batch = init_actor_carry((batch_size, MAX_FIGHTERS), base_cfg)
    c_carry_batch = init_critic_carry((batch_size,), base_cfg)
    a_rst_batch = jnp.zeros((batch_size, MAX_FIGHTERS), dtype=jnp.bool_)
    c_rst_batch = jnp.zeros((batch_size,), dtype=jnp.bool_)

    def compute_grads(compute_dtype: str):
        cfg = NetworkConfig(
            d_model=base_cfg.d_model,
            d_ent=base_cfg.d_ent,
            d_kv=base_cfg.d_kv,
            num_heads=base_cfg.num_heads,
            num_attn_layers=base_cfg.num_attn_layers,
            gru_hidden=base_cfg.gru_hidden,
            ffn_mult=base_cfg.ffn_mult,
            critic_d_model=base_cfg.critic_d_model,
            critic_d_ent=base_cfg.critic_d_ent,
            critic_d_kv=base_cfg.critic_d_kv,
            critic_num_heads=base_cfg.critic_num_heads,
            critic_num_attn_layers=base_cfg.critic_num_attn_layers,
            critic_gru_hidden=base_cfg.critic_gru_hidden,
            critic_ffn_mult=base_cfg.critic_ffn_mult,
            compute_dtype=compute_dtype,
        )
        actor = EntityAttentionActor(config=cfg)
        critic = PrivilegedCTDECritic(config=cfg)

        @jax.jit
        def _grad_fn(p):
            def loss_fn(p_in):
                ao = actor.apply(p_in.actor, obs_batch, a_carry_batch, a_rst_batch)
                lp, ent = evaluate_actions(ao.logits, amask_batch, action_batch)
                vals, _ = critic.apply(p_in.critic, cstate_batch, c_carry_batch, c_rst_batch)
                return -jnp.mean(lp) - 0.01 * jnp.mean(ent) + 0.5 * jnp.mean((vals - 0.5) ** 2)

            return jax.grad(loss_fn)(p)

        return _grad_fn(params)

    grads_f32 = compute_grads("float32")
    flat_f32 = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(grads_f32)])
    norm_f32 = float(jnp.linalg.norm(flat_f32))
    assert norm_f32 > 0.0

    for dtype_name in ("bfloat16", "float16"):
        grads_mp = compute_grads(dtype_name)
        flat_mp = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(grads_mp)])
        rel_err = float(jnp.linalg.norm(flat_mp - flat_f32)) / norm_f32
        assert rel_err < 0.02, f"{dtype_name} relative gradient error {rel_err:.6f} >= 0.02"
