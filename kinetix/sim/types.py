"""Static-shape JAX PyTree state, action, event, and observation types."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from kinetix.sim.config import MAX_EVENTS_PER_TICK


class Action(NamedTuple):
    """Factorized multi-discrete action for all MAX_FIGHTERS slots.

    Each field has shape (MAX_FIGHTERS,) with integer dtypes:
      move:       0..8 (0=stop, 1..8=8 compass directions)
      aim:        0..32 (33 target-relative polar offsets)
      verb:       0..15 (16 discrete verbs)
      range_tier: 0..3 (0=self, 1=4.0m, 2=7.5m, 3=11.0m)
    """

    move: jnp.ndarray  # int32[4]
    aim: jnp.ndarray  # int32[4]
    verb: jnp.ndarray  # int32[4]
    range_tier: jnp.ndarray  # int32[4]


class ActionMask(NamedTuple):
    """Per-fighter boolean action masks for factorized heads."""

    move: jnp.ndarray  # bool[4, 9]
    aim: jnp.ndarray  # bool[4, 33]
    verb: jnp.ndarray  # bool[4, 16]
    range_tier: jnp.ndarray  # bool[4, 4]


class FighterState(NamedTuple):
    """All per-fighter arrays (leading dimension MAX_FIGHTERS = 4)."""

    active: jnp.ndarray  # bool[4]
    alive: jnp.ndarray  # bool[4]
    team: jnp.ndarray  # int8[4]
    element_mask: jnp.ndarray  # bool[4, 4]
    pos: jnp.ndarray  # float32[4, 3]
    vel: jnp.ndarray  # float32[4, 3]
    aim: jnp.ndarray  # float32[4] radians in [0, 2*pi)
    hp: jnp.ndarray  # float32[4]
    max_hp: jnp.ndarray  # float32[4]
    energy: jnp.ndarray  # float32[4]
    power_scale: jnp.ndarray  # float32[4]
    energy_regen: jnp.ndarray  # float32[4]
    cooldowns: jnp.ndarray  # int16[4, 16]
    cast_ability: jnp.ndarray  # uint8[4]
    cast_timer: jnp.ndarray  # int16[4]
    cast_startup: jnp.ndarray  # int16[4]
    cast_range_tier: jnp.ndarray  # uint8[4]
    cast_aim: jnp.ndarray  # float32[4]
    cast_energy_spent: jnp.ndarray  # float32[4]
    recovery_ticks: jnp.ndarray  # int16[4]
    guard_ticks: jnp.ndarray  # int16[4]
    guard_elapsed: jnp.ndarray  # int16[4]
    dash_ticks: jnp.ndarray  # int16[4]
    dash_dir: jnp.ndarray  # float32[4, 2]
    dash_speed: jnp.ndarray  # float32[4]
    dash_hit_bitmask: jnp.ndarray  # uint8[4]
    iframe_ticks: jnp.ndarray  # int16[4]
    empowered_ticks: jnp.ndarray  # int16[4]
    ignited_ticks: jnp.ndarray  # int16[4]
    ignited_dps: jnp.ndarray  # float32[4]
    ignited_src: jnp.ndarray  # int8[4]
    wet_ticks: jnp.ndarray  # int16[4]
    chilled_ticks: jnp.ndarray  # int16[4]
    stunned_ticks: jnp.ndarray  # int16[4]
    armored_ticks: jnp.ndarray  # int16[4]
    armor_reduction: jnp.ndarray  # float32[4]
    last_verb: jnp.ndarray  # uint8[4]
    los_mask: jnp.ndarray  # bool[4, 4]
    last_seen_pos: jnp.ndarray  # float32[4, 4, 3]
    last_seen_age: jnp.ndarray  # int16[4, 4]


class ProjectileState(NamedTuple):
    """Static pool of MAX_PROJECTILES = 32 projectiles."""

    active: jnp.ndarray  # bool[32]
    pos: jnp.ndarray  # float32[32, 3]
    vel: jnp.ndarray  # float32[32, 3]
    radius: jnp.ndarray  # float32[32]
    owner_id: jnp.ndarray  # int8[32]
    team: jnp.ndarray  # int8[32]
    element_id: jnp.ndarray  # uint8[32]
    ability_id: jnp.ndarray  # uint8[32]
    damage: jnp.ndarray  # float32[32]
    knockback: jnp.ndarray  # float32[32]
    ttl: jnp.ndarray  # int16[32]
    hit_bitmask: jnp.ndarray  # uint8[32]
    flags: jnp.ndarray  # uint8[32]


class ZoneState(NamedTuple):
    """Static pool of MAX_ZONES = 16 elemental/reaction zones."""

    active: jnp.ndarray  # bool[16]
    pos: jnp.ndarray  # float32[16, 3]
    vel: jnp.ndarray  # float32[16, 2]
    radius: jnp.ndarray  # float32[16]
    height: jnp.ndarray  # float32[16]
    kind: jnp.ndarray  # uint8[16]
    element_id: jnp.ndarray  # uint8[16]
    owner_id: jnp.ndarray  # int8[16]
    owner_team: jnp.ndarray  # int8[16]
    ttl: jnp.ndarray  # int16[16]
    max_ttl: jnp.ndarray  # int16[16]
    power: jnp.ndarray  # float32[16]
    triggered: jnp.ndarray  # bool[16]


class PillarState(NamedTuple):
    """Static pool of MAX_PILLARS = 16 pillars (0..3 static monoliths, 4..15 dynamic)."""

    active: jnp.ndarray  # bool[16]
    is_static: jnp.ndarray  # bool[16]
    pos: jnp.ndarray  # float32[16, 3]
    radius: jnp.ndarray  # float32[16]
    height: jnp.ndarray  # float32[16]
    hp: jnp.ndarray  # float32[16]
    max_hp: jnp.ndarray  # float32[16]
    owner_id: jnp.ndarray  # int8[16]
    owner_team: jnp.ndarray  # int8[16]
    ttl: jnp.ndarray  # int16[16]


class ObjectiveState(NamedTuple):
    """Central Spirit Shrine and Overtime Shrinking Storm state."""

    shrine_active: jnp.ndarray  # bool scalar
    shrine_progress: jnp.ndarray  # float32 scalar (0..1)
    shrine_team: jnp.ndarray  # int8 scalar (-1 none/contested, 0 or 1)
    shrine_respawn_ticks: jnp.ndarray  # int16 scalar
    storm_active: jnp.ndarray  # bool scalar
    storm_radius: jnp.ndarray  # float32 scalar


class TickEvents(NamedTuple):
    """Fixed-size per-tick event buffer for replay logging and reward shaping."""

    valid: jnp.ndarray  # bool[MAX_EVENTS_PER_TICK]
    event_type: jnp.ndarray  # uint8[MAX_EVENTS_PER_TICK]
    src: jnp.ndarray  # int8[MAX_EVENTS_PER_TICK]
    dst: jnp.ndarray  # int8[MAX_EVENTS_PER_TICK]
    ability_id: jnp.ndarray  # uint8[MAX_EVENTS_PER_TICK]
    reaction_id: jnp.ndarray  # uint8[MAX_EVENTS_PER_TICK]
    value: jnp.ndarray  # float32[MAX_EVENTS_PER_TICK]
    pos: jnp.ndarray  # float32[MAX_EVENTS_PER_TICK, 3]


def empty_tick_events() -> TickEvents:
    """Return an empty fixed-shape TickEvents buffer."""
    n = MAX_EVENTS_PER_TICK
    return TickEvents(
        valid=jnp.zeros((n,), dtype=jnp.bool_),
        event_type=jnp.zeros((n,), dtype=jnp.uint8),
        src=jnp.full((n,), -1, dtype=jnp.int8),
        dst=jnp.full((n,), -1, dtype=jnp.int8),
        ability_id=jnp.zeros((n,), dtype=jnp.uint8),
        reaction_id=jnp.zeros((n,), dtype=jnp.uint8),
        value=jnp.zeros((n,), dtype=jnp.float32),
        pos=jnp.zeros((n, 3), dtype=jnp.float32),
    )


def append_event(
    events: TickEvents,
    cond: jnp.ndarray,
    event_type: int | jnp.ndarray,
    src: int | jnp.ndarray,
    dst: int | jnp.ndarray,
    ability_id: int | jnp.ndarray,
    reaction_id: int | jnp.ndarray,
    value: float | jnp.ndarray,
    pos: jnp.ndarray,
    *,
    record_events: bool = True,
) -> TickEvents:
    """Branchlessly append one event to the first free slot if cond is True."""
    if not record_events:
        return events
    free = ~events.valid
    has_free = jnp.any(free)
    slot = jnp.argmax(free)
    do_write = cond & has_free
    idx_mask = jnp.arange(MAX_EVENTS_PER_TICK) == slot
    write_mask = idx_mask & do_write
    return TickEvents(
        valid=jnp.where(write_mask, True, events.valid),
        event_type=jnp.where(write_mask, jnp.uint8(event_type), events.event_type),
        src=jnp.where(write_mask, jnp.int8(src), events.src),
        dst=jnp.where(write_mask, jnp.int8(dst), events.dst),
        ability_id=jnp.where(write_mask, jnp.uint8(ability_id), events.ability_id),
        reaction_id=jnp.where(write_mask, jnp.uint8(reaction_id), events.reaction_id),
        value=jnp.where(write_mask, jnp.float32(value), events.value),
        pos=jnp.where(write_mask[:, None], pos.astype(jnp.float32), events.pos),
    )


class EnvState(NamedTuple):
    """Complete static-shape environment state."""

    tick: jnp.ndarray  # int32 scalar
    done: jnp.ndarray  # bool scalar
    winner_team: jnp.ndarray  # int8 scalar
    win_reason: jnp.ndarray  # uint8 scalar
    rng_key: jnp.ndarray  # uint32[2]
    fighters: FighterState
    projectiles: ProjectileState
    zones: ZoneState
    pillars: PillarState
    objectives: ObjectiveState


class ActorObservation(NamedTuple):
    """Entity-centric egocentric actor observation per fighter (leading dim MAX_FIGHTERS=4).

    Designed for entity-attention + GRU/Transformer policies (CTDE).
    Enemies behind LoS are masked and replaced with their decaying last-seen ghost.
    """

    self_features: jnp.ndarray  # float32[4, 63]
    fighter_tokens: jnp.ndarray  # float32[4, 4, 30]
    fighter_mask: jnp.ndarray  # bool[4, 4]
    projectile_tokens: jnp.ndarray  # float32[4, 32, 19]
    projectile_mask: jnp.ndarray  # bool[4, 32]
    zone_tokens: jnp.ndarray  # float32[4, 16, 14]
    zone_mask: jnp.ndarray  # bool[4, 16]
    pillar_tokens: jnp.ndarray  # float32[4, 16, 10]
    pillar_mask: jnp.ndarray  # bool[4, 16]
    global_features: jnp.ndarray  # float32[4, 12]


class CriticState(NamedTuple):
    """Unmasked privileged global state for the asymmetric CTDE critic."""

    fighter_tokens: jnp.ndarray  # float32[4, 32]
    fighter_mask: jnp.ndarray  # bool[4]
    projectile_tokens: jnp.ndarray  # float32[32, 19]
    projectile_mask: jnp.ndarray  # bool[32]
    zone_tokens: jnp.ndarray  # float32[16, 14]
    zone_mask: jnp.ndarray  # bool[16]
    pillar_tokens: jnp.ndarray  # float32[16, 10]
    pillar_mask: jnp.ndarray  # bool[16]
    global_features: jnp.ndarray  # float32[17]


class StepInfo(NamedTuple):
    """Auxiliary outputs returned alongside each step."""

    events: TickEvents
    damage_dealt: jnp.ndarray  # float32[4]
    reactions_triggered: jnp.ndarray  # int32[4]
    shrine_captured_by: jnp.ndarray  # int8 scalar (-1 if none)
    feint_cancels: jnp.ndarray  # bool[4]
