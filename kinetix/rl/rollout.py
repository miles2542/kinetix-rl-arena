"""Vectorized JAX rollout collection, pure-JAX dummy opponent, and .kxr telemetry bridge."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from kinetix.replay.codec import AITelemetryFrame, KxrReplay, ReplayRecorder, save_kxr
from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.rl.networks import (
    KXR_ATTN_NONE_ID,
    EntityAttentionActor,
    NetworkConfig,
    PrivilegedCTDECritic,
    RLParams,
    init_actor_carry,
    init_critic_carry,
    sample_action,
)
from kinetix.sim.config import (
    MAX_FIGHTERS,
    angle_to_polar_aim_bin,
    VERB_FIRE_1,
    VERB_IDLE,
    VERB_PRIMARY,
    VERB_DASH,
    VERB_GUARD_OR_CANCEL,
    VERB_WATER_1,
    VERB_EARTH_1,
    VERB_AIR_1,
    VERB_FIRE_2,
    VERB_AIR_3,
    POLAR_AIM_CENTER_BIN,
    EnvConfig,
    default_config,
)
from kinetix.sim.env import reset, step
from kinetix.sim.arena import OCT_NORMALS
from kinetix.sim.obs import compute_reference_bearing, build_actor_observation, build_critic_state, get_action_mask
from kinetix.sim.types import Action, ActionMask, ActorObservation, CriticState, EnvState

TWO_PI: float = 2.0 * math.pi
OpponentPolicyFn = Callable[[EnvState, ActionMask, jnp.ndarray], Action]


class RolloutCarry(NamedTuple):
    """Persistent state carried across vectorized rollout chunks."""

    env_state: EnvState  # leading dim (N,)
    actor_carry: jnp.ndarray  # float32[N, 4, H]
    opp_actor_carry: jnp.ndarray  # float32[N, 4, H]
    critic_carry: jnp.ndarray  # float32[N, H]
    prev_done: jnp.ndarray  # bool[N]
    learner_team: jnp.ndarray  # int8[N]
    rng_key: jnp.ndarray  # PRNGKey


class Transition(NamedTuple):
    """Single-tick batch of transitions (leading dims (T, N, ...))."""

    obs: ActorObservation
    critic_state: CriticState
    action_mask: ActionMask
    action: Action
    log_prob: jnp.ndarray  # float32[T, N, 4]
    values: jnp.ndarray  # float32[T, N, 2]
    rewards: jnp.ndarray  # float32[T, N, 4]
    done: jnp.ndarray  # bool[T, N]
    prev_done: jnp.ndarray  # bool[T, N]
    learner_mask: jnp.ndarray  # bool[T, N, 4]
    team_id: jnp.ndarray  # int8[T, N, 4]
    active_mask: jnp.ndarray  # bool[T, N, 4]
    alive_mask: jnp.ndarray  # bool[T, N, 4] (pre-step alive mask matching env reward gating)
    winner_team: jnp.ndarray  # int8[T, N]
    learner_team: jnp.ndarray  # int8[T, N]


class RolloutBatch(NamedTuple):
    """T-step recurrent rollout batch with initial carries and terminal bootstrap values."""

    transitions: Transition
    init_actor_carry: jnp.ndarray  # float32[N, 4, H]
    init_critic_carry: jnp.ndarray  # float32[N, H]
    last_values: jnp.ndarray  # float32[N, 2]


def sample_element_masks(rng_key: jnp.ndarray, num_envs: int, loadout_probs: jnp.ndarray | None = None) -> jnp.ndarray:
    """Sample uniform non-empty 4-element bitmasks (1..15) of shape bool[num_envs, 4, 4]."""
    if loadout_probs is None:
        ints = jax.random.randint(rng_key, (num_envs, MAX_FIGHTERS), 1, 16, dtype=jnp.int32)
    else:
        logits = jnp.where(loadout_probs > 0, jnp.log(jnp.maximum(loadout_probs, jnp.float32(1e-8))), -jnp.inf)
        ints = jax.random.categorical(rng_key, logits, shape=(num_envs, MAX_FIGHTERS)) + 1
    bits = jnp.arange(4, dtype=jnp.int32)[None, None, :]
    return ((ints[..., None] >> bits) & 1).astype(jnp.bool_)


def dummy_bot_action(state: EnvState, mask: ActionMask, rng_key: jnp.ndarray) -> Action:
    """Pure-JAX scripted dummy opponent for CPU learning sanity tests.

    Moves slowly toward the nearest alive enemy and fires PRIMARY every ~12 ticks.
    """
    f = state.fighters
    # Pairwise distances (4, 4)
    diff = f.pos[None, :, :2] - f.pos[:, None, :2]  # (i, j, 2): vector from i to j
    dist2 = jnp.sum(diff * diff, axis=-1)
    is_enemy = (f.team[:, None] != f.team[None, :]) & f.active[None, :] & f.alive[None, :]
    score = jnp.where(is_enemy, dist2, jnp.float32(1e9))
    target_idx = jnp.argmin(score, axis=-1)  # (4,)

    to_target = diff[jnp.arange(MAX_FIGHTERS), target_idx]  # (4, 2)
    dist = jnp.sqrt(jnp.sum(to_target * to_target, axis=-1) + 1e-8)
    ang = jnp.mod(jnp.arctan2(to_target[:, 1], to_target[:, 0]), TWO_PI)

    ref_ang, _, _ = compute_reference_bearing(f)
    aim_sector = angle_to_polar_aim_bin(ang, ref_ang)
    move_sector = jnp.mod(jnp.round(ang / (math.pi / 4.0)).astype(jnp.int32), 8) + 1
    want_move = jnp.where(dist > 6.0, move_sector, jnp.int32(0))
    move_ok = mask.move[jnp.arange(MAX_FIGHTERS), want_move]
    move = jnp.where(move_ok, want_move, jnp.int32(0))

    # Fire PRIMARY periodically when available
    fire_tick = (state.tick % 12) == 0
    can_primary = mask.verb[:, VERB_PRIMARY]
    can_f1 = mask.verb[:, VERB_FIRE_1]
    verb = jnp.where(
        fire_tick & can_primary,
        jnp.int32(VERB_PRIMARY),
        jnp.where(((state.tick % 30) == 5) & can_f1, jnp.int32(VERB_FIRE_1), jnp.int32(VERB_IDLE)),
    )
    range_tier = jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int32)
    return Action(move=move, aim=aim_sector, verb=verb, range_tier=range_tier)


def sparring_bot_action(state: EnvState, mask: ActionMask, rng_key: jax.Array) -> Action:
    """Pressure visible enemies, lead shots, and evade approaching projectiles."""
    f = state.fighters
    rows = jnp.arange(MAX_FIGHTERS)
    ref_ang, has_target, _ = compute_reference_bearing(f)
    enemy = (f.team[:, None] != f.team[None, :]) & (f.active & f.alive)[None, :]
    eff_pos = jnp.where(f.los_mask[..., None], f.pos[None, :, :], f.last_seen_pos)
    delta = eff_pos[..., :2] - f.pos[:, None, :2]
    d2 = jnp.sum(delta * delta, axis=-1)
    target = jnp.argmin(jnp.where(enemy, d2, jnp.inf), axis=-1)
    dist = jnp.sqrt(d2[rows, target] + 1e-8)
    target_vel = jnp.where(f.los_mask[rows, target, None], f.vel[target, :2], 0.0)
    lead = eff_pos[rows, target, :2] + target_vel * jnp.clip(dist / 20.0, 0.0, 0.5)[:, None]
    to_lead = lead - f.pos[:, :2]
    lead_ang = jnp.arctan2(to_lead[:, 1], to_lead[:, 0])
    aim = angle_to_polar_aim_bin(lead_ang, ref_ang)
    ang = jnp.arctan2(delta[rows, target, 1], delta[rows, target, 0])
    sector = jnp.round(ang / (math.pi / 4.0)).astype(jnp.int32)
    strafe = jnp.where((state.tick // 25) % 2 == 0, 2, -2)
    move = jnp.mod(sector + jnp.where(dist > 7.5, 0, jnp.where(dist < 3.5, 4, strafe)), 8) + 1
    radius = jnp.sqrt(jnp.sum(f.pos[:, :2] ** 2, axis=-1) + 1e-8)
    min_wall = jnp.min(state.objectives.storm_radius * math.cos(math.pi / 8.0) - f.pos[:, :2] @ OCT_NORMALS.T, axis=-1)
    inward = (state.objectives.storm_active & (radius > 0.85 * state.objectives.storm_radius)) | (min_wall < 2.0)
    inward_sector = jnp.round(jnp.arctan2(-f.pos[:, 1], -f.pos[:, 0]) / (math.pi / 4.0)).astype(jnp.int32)
    move = jnp.where(inward, jnp.mod(inward_sector, 8) + 1, jnp.where(has_target, move, 0))

    p = state.projectiles
    from_projectile = f.pos[:, None, :2] - p.pos[None, :, :2]
    pd2 = jnp.sum(from_projectile ** 2, axis=-1)
    threat = p.active[None, :] & (p.team[None, :] != f.team[:, None]) & (pd2 < 4.5 ** 2) & (jnp.sum(p.vel[None, :, :2] * from_projectile, axis=-1) > 0.0)
    threat_idx = jnp.argmin(jnp.where(threat, pd2, jnp.inf), axis=-1)
    incoming_ang = jnp.arctan2(p.pos[threat_idx, 1] - f.pos[:, 1], p.pos[threat_idx, 0] - f.pos[:, 0])
    dodge_ang = jnp.arctan2(p.vel[threat_idx, 1], p.vel[threat_idx, 0]) + math.pi / 2.0
    dodge_move = jnp.mod(jnp.round(dodge_ang / (math.pi / 4.0)).astype(jnp.int32), 8) + 1
    dodge = jnp.any(threat, axis=-1) & mask.verb[:, VERB_DASH] & mask.move[rows, dodge_move]
    guard = jnp.any(threat, axis=-1) & ~dodge & mask.verb[:, VERB_GUARD_OR_CANCEL]

    choices = jnp.array([VERB_FIRE_2, VERB_AIR_3, VERB_FIRE_1, VERB_WATER_1, VERB_EARTH_1, VERB_AIR_1, VERB_PRIMARY])
    available = mask.verb[:, choices] & ((jnp.arange(7)[None, :] >= 2) | (dist[:, None] <= 4.5))
    offense = choices[jnp.argmax(available, axis=-1)]
    fire = has_target & f.los_mask[rows, target] & (dist <= 12.0) & jnp.any(available, axis=-1)
    verb = jnp.where(dodge, VERB_DASH, jnp.where(guard, VERB_GUARD_OR_CANCEL, jnp.where(fire, offense, VERB_IDLE)))
    move = jnp.where(dodge, dodge_move, move)
    aim = jnp.where(dodge | guard, angle_to_polar_aim_bin(jnp.where(dodge, dodge_ang, incoming_ang), ref_ang), aim)
    range_tier = jnp.where(dist <= 4.5, 1, jnp.where(dist <= 8.5, 2, 3))

    def legal(value, allowed, fallback):
        fallback = jnp.where(allowed[:, fallback], fallback, jnp.argmax(allowed, axis=-1))
        return jnp.where(allowed[rows, value], value, fallback).astype(jnp.int32)

    return Action(legal(move, mask.move, 0), legal(aim, mask.aim, POLAR_AIM_CENTER_BIN), legal(verb, mask.verb, VERB_IDLE), legal(range_tier, mask.range_tier, 0))


def init_rollout_carry(
    rng_key: jnp.ndarray,
    num_envs: int,
    net_config: NetworkConfig = NetworkConfig(),
    env_config: EnvConfig | None = None,
    *,
    active_mask: jnp.ndarray | None = None,
    fixed_element_masks: jnp.ndarray | None = None,
    loadout_probs: jnp.ndarray | None = None,
    use_team_symmetry: bool = True,
) -> RolloutCarry:
    """Initialize vectorized environments and zero GRU carries."""
    if env_config is None:
        env_config = default_config()
    if active_mask is None:
        active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)

    k_env, k_elem, k_team, k_next = jax.random.split(rng_key, 4)
    env_keys = jax.random.split(k_env, num_envs)
    if fixed_element_masks is not None:
        elem_masks = jnp.broadcast_to(
            fixed_element_masks.astype(jnp.bool_)[None, :, :], (num_envs, MAX_FIGHTERS, 4)
        )
    else:
        elem_masks = sample_element_masks(k_elem, num_envs, loadout_probs)

    env_state = jax.vmap(reset, in_axes=(0, 0, None, None))(
        env_keys, elem_masks, active_mask, env_config
    )
    if use_team_symmetry:
        learner_team = jax.random.randint(k_team, (num_envs,), 0, 2, dtype=jnp.int8)
    else:
        learner_team = jnp.zeros((num_envs,), dtype=jnp.int8)

    return RolloutCarry(
        env_state=env_state,
        actor_carry=init_actor_carry((num_envs, MAX_FIGHTERS), net_config),
        opp_actor_carry=init_actor_carry((num_envs, MAX_FIGHTERS), net_config),
        critic_carry=init_critic_carry((num_envs,), net_config),
        prev_done=jnp.zeros((num_envs,), dtype=jnp.bool_),
        learner_team=learner_team,
        rng_key=k_next,
    )


def slots_per_team_from_active_mask(active_mask: Any | None) -> int:
    """Infer static slots_per_team (1 for 1v1, 2 for 2v2) from active_mask."""
    if active_mask is None:
        return 1
    if isinstance(active_mask, jax.core.Tracer):
        return 2
    arr = np.asarray(active_mask, dtype=bool)
    return 2 if (bool(arr[1]) or bool(arr[3])) else 1


def gather_team_slots(
    tree: Any,
    team_ids: jnp.ndarray,
    slots_per_team: int,
    *,
    slot_axis: int,
) -> Any:
    """Branchlessly gather `slots_per_team` slots for `team_ids` (0 or 1) along `slot_axis`."""
    if slots_per_team not in (1, 2):
        raise ValueError(f"slots_per_team must be 1 or 2, got {slots_per_team}")

    def _gather(x: jnp.ndarray) -> jnp.ndarray:
        t0 = jax.lax.slice_in_dim(x, 0, slots_per_team, axis=slot_axis)
        t1 = jax.lax.slice_in_dim(x, 2, 2 + slots_per_team, axis=slot_axis)
        is_t0 = (team_ids == 0).reshape(team_ids.shape + (1,) * (x.ndim - team_ids.ndim))
        return jnp.where(is_t0, t0, t1)

    return jax.tree.map(_gather, tree)


def scatter_team_slots(
    learner_tree: Any,
    opp_tree: Any,
    learner_team: jnp.ndarray,
    slots_per_team: int,
    *,
    slot_axis: int,
) -> Any:
    """Scatter `(..., S, ...)` learner and opponent PyTrees back to `(..., 4, ...)`."""
    if slots_per_team not in (1, 2):
        raise ValueError(f"slots_per_team must be 1 or 2, got {slots_per_team}")

    def _scatter(l_leaf: jnp.ndarray, o_leaf: jnp.ndarray) -> jnp.ndarray:
        is_t0 = (learner_team == 0).reshape(
            learner_team.shape + (1,) * (l_leaf.ndim - learner_team.ndim)
        )
        t0 = jnp.where(is_t0, l_leaf, o_leaf)
        t1 = jnp.where(is_t0, o_leaf, l_leaf)
        if slots_per_team == 2:
            return jnp.concatenate([t0, t1], axis=slot_axis)
        zeros = jnp.zeros_like(t0)
        return jnp.concatenate([t0, zeros, t1, zeros], axis=slot_axis)

    return jax.tree.map(_scatter, learner_tree, opp_tree)


def gather_1v1_both_slots(tree: Any, *, slot_axis: int) -> Any:
    """Slice active 1v1 slots [0, 2] along `slot_axis` without dynamic shapes."""
    return jax.tree.map(
        lambda x: jax.lax.slice_in_dim(x, 0, MAX_FIGHTERS, stride=2, axis=slot_axis),
        tree,
    )


def scatter_1v1_both_slots(tree: Any, *, slot_axis: int) -> Any:
    """Scatter 2-slot [team0, team1] PyTree back to 4 slots [t0, 0, t1, 0] along `slot_axis`."""

    def _scatter(x: jnp.ndarray) -> jnp.ndarray:
        t0 = jax.lax.slice_in_dim(x, 0, 1, axis=slot_axis)
        t1 = jax.lax.slice_in_dim(x, 1, 2, axis=slot_axis)
        zeros = jnp.zeros_like(t0)
        return jnp.concatenate([t0, zeros, t1, zeros], axis=slot_axis)

    return jax.tree.map(_scatter, tree)


def _where_batch(cond: jnp.ndarray, new_tree: Any, old_tree: Any) -> Any:
    """Broadcast leading-axis boolean mask cond[N] over every leaf of a PyTree."""

    def _sel(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        shape = cond.shape + (1,) * (a.ndim - cond.ndim)
        return jnp.where(cond.reshape(shape), a, b)

    return jax.tree.map(_sel, new_tree, old_tree)


def step_macro(state, action, config, *, action_repeat: int = 2, record_events: bool = False):
    """Advance physics while firing the requested verb only on the first tick."""
    if action_repeat not in (1, 2):
        raise ValueError("action_repeat must be 1 or 2")
    s1, r0, d0, info0 = step(state, action, config, record_events=record_events)
    if action_repeat == 1:
        return s1, r0, d0, info0
    act1 = action._replace(verb=jnp.zeros_like(action.verb), range_tier=jnp.zeros_like(action.range_tier))
    s2, r1, d1, info1 = step(s1, act1, config, record_events=record_events)
    return s2, r0 + r1, d0 | d1, info1


def collect_rollout(
    carry: RolloutCarry,
    learner_params: RLParams,
    opponent_params: Any,
    *,
    rollout_len: int,
    action_repeat: int = 2,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    active_mask: jnp.ndarray | None = None,
    fixed_element_masks: jnp.ndarray | None = None,
    loadout_probs: jnp.ndarray | None = None,
    use_team_symmetry: bool = True,
    train_both_teams: bool = False,
    opponent_policy_fn: OpponentPolicyFn | None = None,
) -> tuple[RolloutCarry, RolloutBatch]:
    """Collect a T-step recurrent rollout with branchless auto-reset and team symmetry."""
    if train_both_teams and opponent_policy_fn is not None:
        raise ValueError(
            "train_both_teams=True requires self-play (opponent_policy_fn must be None)"
        )
    if active_mask is None:
        active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)

    slots_per_team = slots_per_team_from_active_mask(active_mask)
    num_envs = carry.prev_done.shape[0]
    actor = EntityAttentionActor(config=net_config)
    critic = PrivilegedCTDECritic(config=net_config)

    init_a_carry = carry.actor_carry
    init_c_carry = carry.critic_carry

    def _scan_step(c: RolloutCarry, _: None) -> tuple[RolloutCarry, Transition]:
        k_act, k_opp, k_rst, k_elem, k_team, k_next = jax.random.split(c.rng_key, 6)

        obs = jax.vmap(build_actor_observation, in_axes=(0, None))(c.env_state, env_config)
        cstate = jax.vmap(build_critic_state, in_axes=(0, None, 0))(c.env_state, env_config, jnp.full_like(c.learner_team, -1) if train_both_teams else c.learner_team)
        amask = jax.vmap(get_action_mask)(c.env_state)

        values, new_critic_carry = critic.apply(
            learner_params.critic, cstate, c.critic_carry, c.prev_done
        )

        is_learner_slot = c.env_state.fighters.team == c.learner_team[:, None]

        if train_both_teams and opponent_policy_fn is None:
            if slots_per_team == 1:
                obs_act = gather_1v1_both_slots(obs, slot_axis=1)
                amask_act = gather_1v1_both_slots(amask, slot_axis=1)
                a_carry_act = gather_1v1_both_slots(c.actor_carry, slot_axis=1)
                prev_done_act = jnp.broadcast_to(c.prev_done[:, None], (num_envs, 2))
                learner_out = actor.apply(
                    learner_params.actor, obs_act, a_carry_act, prev_done_act
                )
                action_act, learner_lp_act, _ = sample_action(
                    k_act, learner_out.logits, amask_act,
                    actor=actor, params=learner_params.actor, policy_h=learner_out.policy_h,
                )
                action = scatter_1v1_both_slots(action_act, slot_axis=1)
                learner_lp = scatter_1v1_both_slots(learner_lp_act, slot_axis=1)
                next_actor_carry = scatter_1v1_both_slots(learner_out.carry, slot_axis=1)
            else:
                prev_done_f = jnp.broadcast_to(c.prev_done[:, None], (num_envs, MAX_FIGHTERS))
                learner_out = actor.apply(learner_params.actor, obs, c.actor_carry, prev_done_f)
                action, learner_lp, _ = sample_action(
                    k_act, learner_out.logits, amask,
                    actor=actor, params=learner_params.actor, policy_h=learner_out.policy_h,
                )
                next_actor_carry = learner_out.carry
            new_opp_carry = next_actor_carry
        else:
            learner_obs = gather_team_slots(obs, c.learner_team, slots_per_team, slot_axis=1)
            learner_amask = gather_team_slots(amask, c.learner_team, slots_per_team, slot_axis=1)
            learner_a_carry = gather_team_slots(
                c.actor_carry, c.learner_team, slots_per_team, slot_axis=1
            )
            prev_done_s = jnp.broadcast_to(c.prev_done[:, None], (num_envs, slots_per_team))
            learner_out = actor.apply(
                learner_params.actor, learner_obs, learner_a_carry, prev_done_s
            )
            learner_act_s, learner_lp_s, _ = sample_action(
                k_act, learner_out.logits, learner_amask,
                actor=actor, params=learner_params.actor, policy_h=learner_out.policy_h,
            )

            opp_team = jnp.int8(1) - c.learner_team
            if opponent_policy_fn is not None:
                opp_keys = jax.random.split(k_opp, num_envs)
                opp_act_full = jax.vmap(opponent_policy_fn)(c.env_state, amask, opp_keys)
                opp_act_s = gather_team_slots(opp_act_full, opp_team, slots_per_team, slot_axis=1)
                new_opp_carry = c.opp_actor_carry
            else:
                opp_obs = gather_team_slots(obs, opp_team, slots_per_team, slot_axis=1)
                opp_amask = gather_team_slots(amask, opp_team, slots_per_team, slot_axis=1)
                opp_a_carry = gather_team_slots(
                    c.opp_actor_carry, opp_team, slots_per_team, slot_axis=1
                )
                opp_out = actor.apply(opponent_params, opp_obs, opp_a_carry, prev_done_s)
                opp_act_s, _, _ = sample_action(
                    k_opp, opp_out.logits, opp_amask,
                    actor=actor, params=opponent_params, policy_h=opp_out.policy_h,
                )
                new_opp_carry = scatter_team_slots(
                    jnp.zeros_like(opp_out.carry),
                    opp_out.carry,
                    c.learner_team,
                    slots_per_team,
                    slot_axis=1,
                )

            action = scatter_team_slots(
                learner_act_s, opp_act_s, c.learner_team, slots_per_team, slot_axis=1
            )
            learner_lp = scatter_team_slots(
                learner_lp_s,
                jnp.zeros_like(learner_lp_s),
                c.learner_team,
                slots_per_team,
                slot_axis=1,
            )
            next_actor_carry = scatter_team_slots(
                learner_out.carry,
                jnp.zeros_like(learner_out.carry),
                c.learner_team,
                slots_per_team,
                slot_axis=1,
            )

        next_state, rewards, done, _info = jax.vmap(
            lambda s, a, cfg: step_macro(s, a, cfg, action_repeat=action_repeat, record_events=False), in_axes=(0, 0, None)
        )(c.env_state, action, env_config)

        slot_alive = c.env_state.fighters.active & c.env_state.fighters.alive
        learner_mask = slot_alive if train_both_teams else (is_learner_slot & slot_alive)

        transition = Transition(
            obs=obs,
            critic_state=cstate,
            action_mask=amask,
            action=action,
            log_prob=learner_lp.astype(jnp.float32),
            values=values.astype(jnp.float32),
            rewards=rewards.astype(jnp.float32),
            done=done,
            prev_done=c.prev_done,
            learner_mask=learner_mask,
            team_id=c.env_state.fighters.team,
            active_mask=c.env_state.fighters.active,
            alive_mask=c.env_state.fighters.alive,
            winner_team=next_state.winner_team,
            learner_team=c.learner_team,
        )

        # Auto-reset finished environments branchlessly
        reset_keys = jax.random.split(k_rst, num_envs)
        if fixed_element_masks is not None:
            reset_elem = jnp.broadcast_to(
                fixed_element_masks.astype(jnp.bool_)[None, :, :], (num_envs, MAX_FIGHTERS, 4)
            )
        else:
            reset_elem = sample_element_masks(k_elem, num_envs, loadout_probs)
        fresh_states = jax.vmap(reset, in_axes=(0, 0, None, None))(
            reset_keys, reset_elem, active_mask, env_config
        )
        next_env_state = _where_batch(done, fresh_states, next_state)

        if use_team_symmetry:
            sampled_team = jax.random.randint(k_team, (num_envs,), 0, 2, dtype=jnp.int8)
            next_learner_team = jnp.where(done, sampled_team, c.learner_team)
        else:
            next_learner_team = c.learner_team

        next_carry = RolloutCarry(
            env_state=next_env_state,
            actor_carry=next_actor_carry,
            opp_actor_carry=new_opp_carry,
            critic_carry=new_critic_carry,
            prev_done=done,
            learner_team=next_learner_team,
            rng_key=k_next,
        )
        return next_carry, transition

    final_carry, transitions = jax.lax.scan(_scan_step, carry, None, length=rollout_len)

    # Bootstrap V(s_T) for GAE (if done_{T-1} is True, GAE multiplies this by 0.0)
    last_cstate = jax.vmap(build_critic_state, in_axes=(0, None, 0))(final_carry.env_state, env_config, jnp.full_like(final_carry.learner_team, -1) if train_both_teams else final_carry.learner_team)
    last_values, _ = critic.apply(
        learner_params.critic,
        last_cstate,
        final_carry.critic_carry,
        final_carry.prev_done,
    )

    batch = RolloutBatch(
        transitions=transitions,
        init_actor_carry=init_a_carry,
        init_critic_carry=init_c_carry,
        last_values=last_values.astype(jnp.float32),
    )
    return final_carry, batch


def rollout_to_kxr(
    team0_params: RLParams,
    team1_actor_params: Any | None = None,
    *,
    net_config: NetworkConfig = NetworkConfig(),
    env_config: EnvConfig | None = None,
    element_masks: jnp.ndarray | None = None,
    active_mask: jnp.ndarray | None = None,
    seed: int = 42,
    max_ticks: int = 600,
    action_repeat: int = 2,
    policy_ids: tuple[str, str, str, str] = ("rl_team0", "rl_team0", "rl_team1", "rl_team1"),
    policy_elos: tuple[float, float, float, float] = (1500.0, 1500.0, 1500.0, 1500.0),
    output_path: str | Path | None = None,
    team1_policy_fn: OpponentPolicyFn | None = None,
) -> KxrReplay:
    """Run a real match driven by Actor/Critic and export a .kxr replay with live AI telemetry."""
    configure_jax_fp32()
    if env_config is None:
        env_config = default_config()
    if active_mask is None:
        active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)
    if element_masks is None:
        element_masks = jnp.array(
            [
                [True, False, True, False],  # Fire+Earth
                [True, False, True, False],
                [False, True, False, True],  # Water+Air
                [False, True, False, True],
            ],
            dtype=jnp.bool_,
        )
    if team1_actor_params is None:
        team1_actor_params = team0_params.actor

    actor = EntityAttentionActor(config=net_config)
    critic = PrivilegedCTDECritic(config=net_config)

    rng_key = jax.random.PRNGKey(seed)
    rng_key, k_reset = jax.random.split(rng_key)
    state = reset(k_reset, element_masks, active_mask=active_mask, config=env_config)

    a0_carry = init_actor_carry((MAX_FIGHTERS,), net_config)
    a1_carry = init_actor_carry((MAX_FIGHTERS,), net_config)
    c_carry = init_critic_carry((), net_config)

    @jax.jit
    def _tick_fn(st, c0, c1, cc, key):
        k0, k1 = jax.random.split(key)
        obs = build_actor_observation(st, env_config)
        cstate = build_critic_state(st, env_config)
        amask = get_action_mask(st)
        zeros_done = jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_)

        out0 = actor.apply(team0_params.actor, obs, c0, zeros_done)
        act0, _, ent0 = sample_action(
            k0, out0.logits, amask,
            actor=actor, params=team0_params.actor, policy_h=out0.policy_h,
        )

        if team1_policy_fn is not None:
            act1 = team1_policy_fn(st, amask, k1)
            out1_carry = c1
            ent1 = jnp.zeros((MAX_FIGHTERS,), dtype=jnp.float32)
            ids1 = out0.top4_entity_ids
            w1 = jnp.zeros_like(out0.top4_attention_weights)
        else:
            out1 = actor.apply(team1_actor_params, obs, c1, zeros_done)
            act1, _, ent1 = sample_action(
                k1, out1.logits, amask,
                actor=actor, params=team1_actor_params, policy_h=out1.policy_h,
            )
            out1_carry = out1.carry
            ids1 = out1.top4_entity_ids
            w1 = out1.top4_attention_weights

        vals, new_cc = critic.apply(team0_params.critic, cstate, cc, jnp.bool_(False))

        is_t0 = st.fighters.team == 0
        action = jax.tree.map(lambda a, b: jnp.where(is_t0, a, b), act0, act1)
        ent = jnp.where(is_t0, ent0, ent1)
        attn_ids = jnp.where(is_t0[:, None], out0.top4_entity_ids, ids1)
        attn_w = jnp.where(is_t0[:, None], out0.top4_attention_weights, w1)

        return action, out0.carry, out1_carry, new_cc, vals, ent, attn_ids, attn_w

    recorder = ReplayRecorder(
        seed=seed,
        config=env_config,
        policy_ids=policy_ids,
        policy_elos=policy_elos,
        has_ai_telemetry=True,
    )

    if action_repeat not in (1, 2):
        raise ValueError("action_repeat must be 1 or 2")
    physics_step = jax.jit(lambda s, a: step(s, a, env_config))
    for t in range(max_ticks):
        if bool(state.done):
            break
        if t % action_repeat == 0:
            rng_key, k_step = jax.random.split(rng_key)
            action, a0_carry, a1_carry, c_carry, vals, ent, attn_ids, attn_w = _tick_fn(
                state, a0_carry, a1_carry, c_carry, k_step
            )
        else:
            action = action._replace(verb=jnp.zeros_like(action.verb), range_tier=jnp.zeros_like(action.range_tier))
        state, _, _, info = physics_step(state, action)

        vals_np = np.asarray(vals, dtype=np.float32)
        ent_np = np.asarray(ent, dtype=np.float32)
        ids_np = np.asarray(attn_ids, dtype=np.uint8)
        w_np = np.asarray(attn_w, dtype=np.float32)
        teams_np = np.asarray(state.fighters.team, dtype=np.int32)

        wp0 = float(1.0 / (1.0 + math.exp(-float(np.clip(vals_np[0] - vals_np[1], -12.0, 12.0)))))
        wp1 = 1.0 - wp0

        # Map zone pool slots (36..51) to sparse active-zone indices matching KXR1 decoder,
        # and clear any attention target that deactivated on this step.
        f_alive = np.asarray(state.fighters.active & state.fighters.alive, dtype=np.bool_)
        p_act = np.asarray(state.projectiles.active, dtype=np.bool_)
        z_act = np.asarray(state.zones.active, dtype=np.bool_)
        pl_act = np.asarray(state.pillars.active, dtype=np.bool_)
        zone_slot_to_sparse = {int(slot): idx for idx, slot in enumerate(np.flatnonzero(z_act))}

        def _remap_attn(tid: int, w: float) -> tuple[int, float]:
            if tid == KXR_ATTN_NONE_ID or w <= 0.0:
                return KXR_ATTN_NONE_ID, 0.0
            if 0 <= tid < 4:
                return (tid, w) if f_alive[tid] else (KXR_ATTN_NONE_ID, 0.0)
            if 4 <= tid < 36:
                return (tid, w) if p_act[tid - 4] else (KXR_ATTN_NONE_ID, 0.0)
            if 36 <= tid < 52:
                sparse_i = zone_slot_to_sparse.get(tid - 36)
                return (36 + sparse_i, w) if sparse_i is not None else (KXR_ATTN_NONE_ID, 0.0)
            if 52 <= tid < 68:
                return (tid, w) if pl_act[tid - 52] else (KXR_ATTN_NONE_ID, 0.0)
            return tid, w

        ai_frames: list[AITelemetryFrame] = []
        for i in range(MAX_FIGHTERS):
            remapped = [_remap_attn(int(ids_np[i, k]), float(w_np[i, k])) for k in range(4)]
            ai_frames.append(
                AITelemetryFrame(
                    win_prob=wp0 if teams_np[i] == 0 else wp1,
                    entropy=max(0.0, float(ent_np[i])),
                    attn_target_ids=(
                        remapped[0][0],
                        remapped[1][0],
                        remapped[2][0],
                        remapped[3][0],
                    ),
                    attn_weights=(
                        remapped[0][1],
                        remapped[1][1],
                        remapped[2][1],
                        remapped[3][1],
                    ),
                )
            )
        recorder.record_tick(state, tick_events=info.events, ai_telemetry=ai_frames)
        if bool(state.done):
            break

    replay = recorder.build_replay(state)
    if output_path is not None:
        save_kxr(replay, output_path)
    return replay
