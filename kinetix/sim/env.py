"""Pure JAX/XLA 2.5D height-layered combat simulator: reset(), step(), and helpers."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from kinetix.sim.abilities import (
    AIR_PARRY_WINDOW_TICKS,
    DASH_DURATION_TICKS,
    FEINT_MIN_STARTUP_TICK,
    FEINT_RECOVERY_TICKS,
    GUARD_DURATION_TICKS,
    RANGE_TIERS,
    VERB_COOLDOWN_TICKS,
    VERB_ENERGY_COST,
    VERB_RECOVERY_TICKS,
    VERB_STARTUP_TICKS,
    compute_core_verb_params,
)
from kinetix.sim.arena import clamp_to_octagon, ground_height_at, init_static_pillars, is_outside_octagon
from kinetix.sim.config import (
    BASE_MOVE_SPEED,
    DYN_PILLAR_HEIGHT,
    ELEM_AIR,
    ELEM_EARTH,
    ELEM_FIRE,
    ELEM_WATER,
    EVENT_CAST_RELEASE,
    EVENT_CAST_START,
    EVENT_DASH,
    EVENT_FEINT_CANCEL,
    EVENT_GUARD_BLOCK,
    EVENT_HIT,
    EVENT_KO,
    EVENT_PILLAR_BREAK,
    EVENT_PILLAR_SPAWN,
    EVENT_REACTION,
    EVENT_SHRINE_CAPTURE,
    FIGHTER_HEIGHT,
    FIGHTER_RADIUS,
    MAX_ENERGY,
    MAX_FIGHTERS,
    MAX_PILLARS,
    MAX_PROJECTILES,
    MAX_ZONES,
    NUM_AIM,
    POLAR_AIM_OFFSETS_RAD,
    NUM_VERBS,
    PROJ_FLAG_APPLY_CHILL,
    PROJ_FLAG_APPLY_IGNITE,
    PROJ_FLAG_APPLY_WET,
    PROJ_FLAG_ENERGY_ON_HIT,
    PROJ_FLAG_FIRESTORM,
    PROJ_FLAG_GUARD_CRACKER,
    PROJ_FLAG_PIERCING,
    PROJ_FLAG_REFLECTED,
    REACTION_FIRESTORM,
    SHRINE_POS,
    SHRINE_RADIUS,
    STATIC_PILLAR_COUNT,
    VERB_AIR_1,
    VERB_AIR_2,
    VERB_AIR_3,
    VERB_DASH,
    VERB_EARTH_1,
    VERB_EARTH_2,
    VERB_EARTH_3,
    VERB_FIRE_1,
    VERB_FIRE_2,
    VERB_FIRE_3,
    VERB_GUARD_OR_CANCEL,
    VERB_IDLE,
    VERB_PRIMARY,
    VERB_WATER_1,
    VERB_WATER_2,
    VERB_WATER_3,
    WIN_REASON_DRAW,
    WIN_REASON_KO,
    WIN_REASON_ONGOING,
    WIN_REASON_TIMEOUT_HP,
    ZONE_DUST_DEVIL,
    ZONE_FIRE_TRAIL,
    ZONE_INFERNO_TELEGRAPH,
    ZONE_MIST,
    ZONE_MOLTEN,
    ZONE_VORTEX,
    ZONE_WATER_WAKE,
    EnvConfig,
    compute_loadout_stats,
    default_config,
)
from kinetix.sim.obs import compute_reference_bearing, get_action_mask
from kinetix.sim.physics import (
    compute_los_matrix,
    integrate_fighter_vertical,
    resolve_fighter_fighter_collisions,
    resolve_fighter_pillar_collisions,
    safe_norm,
    safe_normalize,
    swept_segment_circle_hit,
    swept_segment_cylinder_3d,
)
from kinetix.sim.reactions import (
    process_world_element_reactions,
    spawn_dynamic_pillar,
    spawn_projectile,
    spawn_zone,
    trigger_hit_reactions,
    trigger_pillar_magma_fracture,
)
from kinetix.sim.types import (
    Action,
    EnvState,
    FighterState,
    ObjectiveState,
    PillarState,
    ProjectileState,
    StepInfo,
    TickEvents,
    ZoneState,
    append_event,
    empty_tick_events,
)

# 9 movement directions: 0=stop, 1..8=0, 45, ..., 315 deg
_MOVE_ANGLES = jnp.array([k * (math.pi / 4.0) for k in range(8)], dtype=jnp.float32)
MOVE_VECS = jnp.concatenate(
    [
        jnp.zeros((1, 2), dtype=jnp.float32),
        jnp.stack([jnp.cos(_MOVE_ANGLES), jnp.sin(_MOVE_ANGLES)], axis=-1),
    ],
    axis=0,
)  # float32[9, 2]

TWO_PI: float = 2.0 * math.pi
WAVE_HEAL_SPENT = 1 << MAX_FIGHTERS


def _pillar_blocks_burst(start, end, pillars):
    """Intersect the chest-height segment with each pillar's finite cylinder."""
    delta = end - start
    start_z = start[..., 2, None] + 0.85
    dz = delta[..., 2, None]
    base = pillars.pos[:, 2]
    top = base + pillars.height
    denom = jnp.where(dz != 0.0, dz, 1.0)
    t_base, t_top = (base - start_z) / denom, (top - start_z) / denom
    lo = jnp.where(dz == 0.0, 0.0, jnp.maximum(0.0, jnp.minimum(t_base, t_top)))
    hi = jnp.where(dz == 0.0, 1.0, jnp.minimum(1.0, jnp.maximum(t_base, t_top)))
    z_overlap = (lo <= hi) & ((dz != 0.0) | ((base <= start_z) & (start_z <= top)))
    offset = pillars.pos[:, :2] - start[..., None, :2]
    dxy = delta[..., None, :2]
    length_sq = jnp.sum(dxy * dxy, axis=-1)
    t = jnp.sum(offset * dxy, axis=-1) / jnp.where(length_sq > 0, length_sq, 1.0)
    closest = offset - jnp.clip(t, lo, hi)[..., None] * dxy
    return jnp.any(pillars.active & z_overlap & (jnp.sum(closest**2, axis=-1) <= pillars.radius**2), axis=-1)


def _passes_own_pillar(ability, owner, fighters, pillars):
    earth_shot = (ability == VERB_EARTH_1) | ((ability == VERB_PRIMARY) & fighters.element_mask[owner, ELEM_EARTH])
    return earth_shot[:, None] & ~pillars.is_static & (owner[:, None] == pillars.owner_id)


def _in_guard_arc(aim_vec, incoming, omni):
    # sin/cos of a cardinal heading can put an exact side hit a few float32 ulps behind the plane.
    return omni | (jnp.sum(aim_vec * -incoming) >= -4 * jnp.finfo(jnp.float32).eps)


def make_element_masks_1v1(mask_team0: int, mask_team1: int) -> jnp.ndarray:
    """Create bool[4, 4] element masks for 1v1 (slots 0 and 2 active)."""
    m0 = [(int(mask_team0) >> b) & 1 for b in range(4)]
    m1 = [(int(mask_team1) >> b) & 1 for b in range(4)]
    return jnp.array([m0, m0, m1, m1], dtype=jnp.bool_)


def make_element_masks_2v2(m0: int, m1: int, m2: int, m3: int) -> jnp.ndarray:
    """Create bool[4, 4] element masks for 2v2 (slots 0,1 vs 2,3)."""
    return jnp.array(
        [[(int(m) >> b) & 1 for b in range(4)] for m in (m0, m1, m2, m3)],
        dtype=jnp.bool_,
    )


def _typed_config(config: EnvConfig) -> EnvConfig:
    defaults = EnvConfig()
    return EnvConfig(*(
        jnp.asarray(value, dtype=default.dtype) for value, default in zip(config, defaults)
    ))


def _engagement_potential(fighters: FighterState) -> tuple[jnp.ndarray, jnp.ndarray]:
    enemy = (fighters.team[:, None] != fighters.team[None, :]) & (
        fighters.active & fighters.alive
    )[None, :]
    distances = safe_norm(fighters.pos[:, None, :2] - fighters.pos[None, :, :2])
    nearest = jnp.min(jnp.where(enemy, distances, 1e3), axis=-1)
    return -jnp.maximum(0.0, nearest - 7.5), jnp.any(enemy, axis=-1)


def reset(
    rng_key: jnp.ndarray,
    element_masks: jnp.ndarray,
    active_mask: jnp.ndarray | None = None,
    config: EnvConfig | None = None,
) -> EnvState:
    """Initialize a fresh EnvState for 1v1 or 2v2 combat."""
    if config is None:
        config = default_config()
    config = _typed_config(config)
    if active_mask is None:
        active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)
    active_mask = active_mask.astype(jnp.bool_)
    element_masks = element_masks.astype(jnp.bool_)

    power_scale, max_hp, energy_regen = compute_loadout_stats(element_masks, config.balance_mode)

    t0_duo = active_mask[1]
    t1_duo = active_mask[3]
    y0 = jnp.where(t0_duo, -3.5, 0.0)
    y2 = jnp.where(t1_duo, -3.5, 0.0)
    init_xy = jnp.array(
        [
            [-10.0, y0],
            [-10.0, 3.5],
            [10.0, y2],
            [10.0, 3.5],
        ],
        dtype=jnp.float32,
    )
    dist_key, angle_key = jax.random.split(rng_key)
    dist = jax.random.uniform(dist_key, (), minval=config.spawn_dist_min, maxval=config.spawn_dist_max)
    angle = jax.random.uniform(angle_key, (), maxval=TWO_PI)
    axis = jnp.array([jnp.cos(angle), jnp.sin(angle)], dtype=jnp.float32)
    side = jnp.array([-1.0, -1.0, 1.0, 1.0], dtype=jnp.float32)
    lateral = jnp.array([y0, 3.5, y2, 3.5], dtype=jnp.float32)
    random_xy = side[:, None] * axis * (dist * 0.5) + lateral[:, None] * jnp.array([-axis[1], axis[0]])
    random_spawn = (config.spawn_dist_min > 0.0) & (config.spawn_dist_max > 0.0)
    random_xy = clamp_to_octagon(random_xy, margin=FIGHTER_RADIUS, arena_radius=config.arena_radius)
    init_xy = jnp.where(random_spawn, random_xy, init_xy)
    init_z = ground_height_at(init_xy, config.plinth_height)
    pos = jnp.concatenate([init_xy, init_z[:, None]], axis=-1)
    aim = jnp.array([0.0, 0.0, math.pi, math.pi], dtype=jnp.float32)
    aim = jnp.where(random_spawn, jnp.mod(aim + angle, TWO_PI), aim)
    team = jnp.array([0, 0, 1, 1], dtype=jnp.int8)

    fighters = FighterState(
        active=active_mask,
        alive=active_mask,
        team=team,
        element_mask=element_masks,
        pos=pos,
        vel=jnp.zeros((MAX_FIGHTERS, 3), dtype=jnp.float32),
        aim=aim,
        hp=jnp.where(active_mask, max_hp, 0.0),
        max_hp=max_hp,
        energy=jnp.where(active_mask, jnp.float32(50.0), jnp.float32(0.0)),
        power_scale=power_scale,
        energy_regen=energy_regen,
        cooldowns=jnp.zeros((MAX_FIGHTERS, NUM_VERBS), dtype=jnp.int16),
        cast_ability=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.uint8),
        cast_timer=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        cast_startup=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        cast_range_tier=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.uint8),
        cast_aim=aim,
        cast_energy_spent=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.float32),
        recovery_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        guard_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        guard_elapsed=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        dash_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        dash_dir=jnp.zeros((MAX_FIGHTERS, 2), dtype=jnp.float32),
        dash_speed=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.float32),
        dash_hit_bitmask=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.uint8),
        iframe_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        empowered_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        ignited_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        ignited_dps=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.float32),
        ignited_src=jnp.full((MAX_FIGHTERS,), -1, dtype=jnp.int8),
        wet_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        chilled_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        stunned_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        armored_ticks=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int16),
        armor_reduction=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.float32),
        last_verb=jnp.zeros((MAX_FIGHTERS,), dtype=jnp.uint8),
        los_mask=jnp.zeros((MAX_FIGHTERS, MAX_FIGHTERS), dtype=jnp.bool_),
        last_seen_pos=jnp.broadcast_to(pos[None, :, :], (MAX_FIGHTERS, MAX_FIGHTERS, 3)),
        last_seen_age=jnp.zeros((MAX_FIGHTERS, MAX_FIGHTERS), dtype=jnp.int16),
    )

    projectiles = ProjectileState(
        active=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.bool_),
        pos=jnp.zeros((MAX_PROJECTILES, 3), dtype=jnp.float32),
        vel=jnp.zeros((MAX_PROJECTILES, 3), dtype=jnp.float32),
        radius=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.float32),
        owner_id=jnp.full((MAX_PROJECTILES,), -1, dtype=jnp.int8),
        team=jnp.full((MAX_PROJECTILES,), -1, dtype=jnp.int8),
        element_id=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.uint8),
        ability_id=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.uint8),
        damage=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.float32),
        knockback=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.float32),
        ttl=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.int16),
        hit_bitmask=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.uint8),
        flags=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.uint8),
    )

    zones = ZoneState(
        active=jnp.zeros((MAX_ZONES,), dtype=jnp.bool_),
        pos=jnp.zeros((MAX_ZONES, 3), dtype=jnp.float32),
        vel=jnp.zeros((MAX_ZONES, 2), dtype=jnp.float32),
        radius=jnp.zeros((MAX_ZONES,), dtype=jnp.float32),
        height=jnp.zeros((MAX_ZONES,), dtype=jnp.float32),
        kind=jnp.zeros((MAX_ZONES,), dtype=jnp.uint8),
        element_id=jnp.zeros((MAX_ZONES,), dtype=jnp.uint8),
        owner_id=jnp.full((MAX_ZONES,), -1, dtype=jnp.int8),
        owner_team=jnp.full((MAX_ZONES,), -1, dtype=jnp.int8),
        ttl=jnp.zeros((MAX_ZONES,), dtype=jnp.int16),
        max_ttl=jnp.zeros((MAX_ZONES,), dtype=jnp.int16),
        power=jnp.zeros((MAX_ZONES,), dtype=jnp.float32),
        triggered=jnp.zeros((MAX_ZONES,), dtype=jnp.bool_),
    )

    pillars = init_static_pillars(config.enable_monoliths)
    objectives = ObjectiveState(
        shrine_active=jnp.bool_(False),
        shrine_progress=jnp.float32(0.0),
        shrine_team=jnp.int8(-1),
        shrine_respawn_ticks=jnp.int16(config.shrine_activate_tick),
        storm_active=jnp.bool_(False),
        storm_radius=jnp.float32(config.storm_start_radius),
    )

    los = compute_los_matrix(fighters, pillars, zones)
    fighters = fighters._replace(los_mask=los)

    return EnvState(
        tick=jnp.int32(0),
        done=jnp.bool_(False),
        winner_team=jnp.int8(-1),
        win_reason=jnp.uint8(WIN_REASON_ONGOING),
        rng_key=rng_key,
        fighters=fighters,
        projectiles=projectiles,
        zones=zones,
        pillars=pillars,
        objectives=objectives,
    )


def _apply_direct_hit(
    fighters: FighterState,
    projectiles: ProjectileState,
    zones: ZoneState,
    events: TickEvents,
    damage_dealt: jnp.ndarray,
    hit_confirm_count: jnp.ndarray,
    reactions_count: jnp.ndarray,
    hit_cond: jnp.ndarray,
    src_id: jnp.ndarray,
    dst_id: jnp.ndarray,
    base_damage: jnp.ndarray,
    knockback_dir: jnp.ndarray,
    knockback_mag: jnp.ndarray,
    knock_up_vz: jnp.ndarray,
    elem_id: jnp.ndarray,
    ability_id: jnp.ndarray,
    guard_cracker: jnp.ndarray,
    apply_ignite: jnp.ndarray,
    apply_wet: jnp.ndarray,
    apply_chill: jnp.ndarray,
    core_params,
    record_events: bool = True,
    parried=False,
) -> tuple[FighterState, ProjectileState, ZoneState, TickEvents, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Apply a direct hit with Guard, Armor, and Cross-Element Reactions (single-traced)."""
    src_id_i = jnp.int32(src_id)
    dst_id_i = jnp.int32(dst_id)
    valid_target = (
        hit_cond
        & fighters.active[dst_id_i]
        & fighters.alive[dst_id_i]
        & (fighters.hp[dst_id_i] > 0.0)
        & (fighters.iframe_ticks[dst_id_i] <= 0)
    )

    dst_aim_vec = jnp.array(
        [jnp.cos(fighters.aim[dst_id_i]), jnp.sin(fighters.aim[dst_id_i])], dtype=jnp.float32
    )
    in_guard_arc = _in_guard_arc(dst_aim_vec, safe_normalize(knockback_dir), core_params.guard_omnidirectional[dst_id_i])
    is_guarded = valid_target & (fighters.guard_ticks[dst_id_i] > 0) & in_guard_arc
    blocked = is_guarded | parried
    first_block = blocked & (fighters.guard_elapsed[dst_id_i] < GUARD_DURATION_TICKS)

    raw_block = core_params.guard_block_frac[dst_id_i]
    eff_block = jnp.where(guard_cracker, raw_block * 0.4, raw_block)
    post_guard_dmg = jnp.where(is_guarded, base_damage * (1.0 - eff_block), base_damage)

    armor_mult = jnp.where(
        fighters.armored_ticks[dst_id_i] > 0, 1.0 - fighters.armor_reduction[dst_id_i], 1.0
    )
    final_dmg = jnp.where(valid_target, post_guard_dmg * armor_mult, 0.0)

    new_guard_ticks = jnp.where(
        is_guarded & guard_cracker, jnp.int16(0), fighters.guard_ticks[dst_id_i]
    )

    zero_kb = is_guarded & core_params.guard_zero_kb_armor[dst_id_i]
    kb_scale = jnp.where(zero_kb, 0.0, jnp.where(is_guarded, 0.35, 1.0))
    add_vxy = jnp.where(valid_target, safe_normalize(knockback_dir) * knockback_mag * kb_scale, 0.0)
    apply_vz = valid_target & (~is_guarded) & (knock_up_vz > 0.0)
    new_vz = jnp.where(apply_vz, jnp.maximum(fighters.vel[dst_id_i, 2], knock_up_vz), fighters.vel[dst_id_i, 2])

    status_ok = valid_target & ((~is_guarded) | guard_cracker)
    src_power = fighters.power_scale[src_id_i]
    new_ign = jnp.where(
        status_ok & apply_ignite,
        jnp.maximum(fighters.ignited_ticks[dst_id_i], jnp.int16(60)),
        fighters.ignited_ticks[dst_id_i],
    )
    new_ign_dps = jnp.where(
        status_ok & apply_ignite, 4.5 * src_power, fighters.ignited_dps[dst_id_i]
    )
    new_ign_src = jnp.where(
        status_ok & apply_ignite, jnp.int8(src_id_i), fighters.ignited_src[dst_id_i]
    )
    new_wet = jnp.where(
        status_ok & apply_wet,
        jnp.maximum(fighters.wet_ticks[dst_id_i], jnp.int16(50)),
        fighters.wet_ticks[dst_id_i],
    )
    new_chill = jnp.where(
        status_ok & apply_chill,
        jnp.maximum(fighters.chilled_ticks[dst_id_i], jnp.int16(40)),
        fighters.chilled_ticks[dst_id_i],
    )

    fighters, projectiles, zones, events, rx_bonus, reactions_count = trigger_hit_reactions(
        fighters=fighters,
        projectiles=projectiles,
        zones=zones,
        events=events,
        hit_cond=status_ok,
        src_id=src_id_i,
        dst_id=dst_id_i,
        hit_elem_id=jnp.uint8(elem_id),
        ability_id=jnp.uint8(ability_id),
        power_scale=src_power,
        reactions_count=reactions_count,
        record_events=record_events,
    )

    total_dmg = final_dmg + rx_bonus
    heal_on_block = jnp.where(first_block, core_params.guard_heal_hp[dst_id_i], 0.0)
    energy_on_block = jnp.where(first_block, core_params.guard_refund_energy[dst_id_i], 0.0)
    post_armor_ticks = jnp.where(
        is_guarded & core_params.guard_zero_kb_armor[dst_id_i],
        jnp.maximum(fighters.armored_ticks[dst_id_i], jnp.int16(10)),
        fighters.armored_ticks[dst_id_i],
    )
    post_armor_red = jnp.where(
        is_guarded & core_params.guard_zero_kb_armor[dst_id_i],
        jnp.maximum(fighters.armor_reduction[dst_id_i], jnp.float32(0.35)),
        fighters.armor_reduction[dst_id_i],
    )

    new_hp = jnp.clip(
        fighters.hp[dst_id_i] - total_dmg + heal_on_block,
        0.0,
        fighters.max_hp[dst_id_i],
    )
    new_energy = jnp.clip(fighters.energy[dst_id_i] + energy_on_block, 0.0, MAX_ENERGY)

    no_rx = rx_bonus <= 0.0
    fighters = fighters._replace(
        hp=fighters.hp.at[dst_id_i].set(new_hp),
        energy=fighters.energy.at[dst_id_i].set(new_energy),
        vel=fighters.vel.at[dst_id_i, :2].add(add_vxy).at[dst_id_i, 2].set(
            new_vz
        ),
        guard_ticks=fighters.guard_ticks.at[dst_id_i].set(new_guard_ticks),
        guard_elapsed=fighters.guard_elapsed.at[dst_id_i].set(
            jnp.where(first_block, jnp.int16(GUARD_DURATION_TICKS), fighters.guard_elapsed[dst_id_i])
        ),
        armored_ticks=fighters.armored_ticks.at[dst_id_i].set(post_armor_ticks),
        armor_reduction=fighters.armor_reduction.at[dst_id_i].set(post_armor_red),
        ignited_ticks=fighters.ignited_ticks.at[dst_id_i].set(
            jnp.where(no_rx, new_ign, fighters.ignited_ticks[dst_id_i])
        ),
        ignited_dps=fighters.ignited_dps.at[dst_id_i].set(
            jnp.where(no_rx, new_ign_dps, fighters.ignited_dps[dst_id_i])
        ),
        ignited_src=fighters.ignited_src.at[dst_id_i].set(
            jnp.where(no_rx, new_ign_src, fighters.ignited_src[dst_id_i])
        ),
        wet_ticks=fighters.wet_ticks.at[dst_id_i].set(
            jnp.where(no_rx, new_wet, fighters.wet_ticks[dst_id_i])
        ),
        chilled_ticks=fighters.chilled_ticks.at[dst_id_i].set(
            jnp.where(no_rx, new_chill, fighters.chilled_ticks[dst_id_i])
        ),
    )

    # Fire Cinder Aegis thermal shockwave pulse on successful block (2.5m radius)
    do_pulse = first_block & core_params.guard_thermal_pulse[dst_id_i]
    pulse_dists = safe_norm(fighters.pos[:, :2] - fighters.pos[dst_id_i, :2][None, :], axis=-1)
    pulse_dz = jnp.abs(fighters.pos[:, 2] - fighters.pos[dst_id_i, 2])
    pulse_targets = (
        do_pulse
        & fighters.active
        & fighters.alive
        & (fighters.iframe_ticks <= 0)
        & (fighters.team != fighters.team[dst_id_i])
        & (pulse_dists <= 2.5)
        & (pulse_dz <= 1.8)
    )
    pulse_dmg = jnp.where(pulse_targets, 6.0 * fighters.power_scale[dst_id_i], 0.0)
    fighters = fighters._replace(
        hp=jnp.maximum(0.0, fighters.hp - pulse_dmg),
        ignited_ticks=jnp.where(
            pulse_targets, jnp.maximum(fighters.ignited_ticks, jnp.int16(30)), fighters.ignited_ticks
        ),
        ignited_dps=jnp.where(
            pulse_targets, jnp.maximum(fighters.ignited_dps, 4.5 * fighters.power_scale[dst_id_i]), fighters.ignited_dps
        ),
        ignited_src=jnp.where(pulse_targets, dst_id_i.astype(jnp.int8), fighters.ignited_src),
    )

    hit_confirm_count = hit_confirm_count.at[src_id_i].add((valid_target & (~is_guarded) & (src_id_i != dst_id_i)).astype(jnp.int32))
    damage_dealt = damage_dealt.at[src_id_i].add(total_dmg)
    damage_dealt = damage_dealt.at[dst_id_i].add(jnp.sum(pulse_dmg))

    events = append_event(
        events,
        blocked,
        EVENT_GUARD_BLOCK,
        dst_id_i,
        src_id_i,
        ability_id,
        0,
        base_damage - final_dmg,
        fighters.pos[dst_id_i],
        record_events=record_events,
    )
    events = append_event(
        events,
        valid_target & (~is_guarded),
        EVENT_HIT,
        src_id_i,
        dst_id_i,
        ability_id,
        0,
        total_dmg,
        fighters.pos[dst_id_i],
        record_events=record_events,
    )
    return fighters, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count


def _release_ability_for_fighter(
    i: jnp.ndarray,
    ab: jnp.ndarray,
    release_cond: jnp.ndarray,
    fighters: FighterState,
    projectiles: ProjectileState,
    zones: ZoneState,
    pillars: PillarState,
    events: TickEvents,
    damage_dealt: jnp.ndarray,
    hit_confirm_count: jnp.ndarray,
    reactions_count: jnp.ndarray,
    core_params,
    config: EnvConfig,
    record_events: bool = True,
) -> tuple[FighterState, ProjectileState, ZoneState, PillarState, TickEvents, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Execute the released ability for fighter i using single-traced merged spawns & AoE loop."""
    pos_i = fighters.pos[i]
    aim_i = fighters.cast_aim[i]
    dir2 = jnp.array([jnp.cos(aim_i), jnp.sin(aim_i)], dtype=jnp.float32)
    team_i = fighters.team[i]
    emp_mult = jnp.where(fighters.empowered_ticks[i] > 0, config.shrine_empower_mult, 1.0)
    pwr = fighters.power_scale[i] * emp_mult
    muzzle = pos_i + jnp.array([dir2[0] * 0.75, dir2[1] * 0.75, 0.9], dtype=jnp.float32)

    tier_dist = RANGE_TIERS[jnp.clip(fighters.cast_range_tier[i], 0, 3)]
    target_xy = clamp_to_octagon(pos_i[:2] + dir2 * tier_dist, margin=0.8, arena_radius=config.arena_radius)
    target_z = ground_height_at(target_xy, config.plinth_height)
    target_pos3 = jnp.array([target_xy[0], target_xy[1], target_z], dtype=jnp.float32)

    # --- 1. Single merged projectile spawn (PRIMARY, FIRE_1, WATER_1, WATER_2, EARTH_1, AIR_1) ---
    is_prim = ab == VERB_PRIMARY
    is_f1 = ab == VERB_FIRE_1
    is_w1 = ab == VERB_WATER_1
    is_w2 = ab == VERB_WATER_2
    is_e1 = ab == VERB_EARTH_1
    is_a1 = ab == VERB_AIR_1
    spawns_proj = release_cond & (is_prim | is_f1 | is_w1 | is_w2 | is_e1 | is_a1)

    prim_flags = (
        jnp.uint8(PROJ_FLAG_ENERGY_ON_HIT)
        | jnp.where(core_params.primary_applies_wet[i], jnp.uint8(PROJ_FLAG_APPLY_WET), jnp.uint8(0))
        | jnp.where(core_params.primary_guard_chip[i], jnp.uint8(PROJ_FLAG_GUARD_CRACKER), jnp.uint8(0))
    )
    p_spd = jnp.where(
        is_prim, core_params.primary_speed[i],
        jnp.where(is_f1, 20.0, jnp.where(is_w1, 26.0, jnp.where(is_w2, 14.0, jnp.where(is_e1, 22.0, 24.0))))
    )
    p_rad = jnp.where(
        is_prim, core_params.primary_radius[i],
        jnp.where(is_f1, 0.45, jnp.where(is_w1, 0.28, jnp.where(is_w2, 1.15, jnp.where(is_e1, 0.55, 0.85))))
    )
    p_dmg = jnp.where(
        is_prim, core_params.primary_damage[i],
        jnp.where(is_f1, 16.0, jnp.where(is_w1, 14.0, jnp.where(is_w2, 13.0, jnp.where(is_e1, 19.0, 13.0))))
    ) * pwr
    p_kb = jnp.where(
        is_prim, core_params.primary_knockback[i],
        jnp.where(is_f1, 4.0, jnp.where(is_w1, 2.0, jnp.where(is_w2, 10.5, jnp.where(is_e1, 11.0, 4.5))))
    )
    p_ttl = jnp.where(
        is_prim, core_params.primary_ttl[i],
        jnp.where(is_f1, 18, jnp.where(is_w1, 16, jnp.where(is_w2, 14, jnp.where(is_e1, 18, 15))))
    ).astype(jnp.int16)
    p_elem = jnp.where(
        is_prim, core_params.primary_elem_id[i],
        jnp.where(is_f1, ELEM_FIRE, jnp.where(is_w1 | is_w2, ELEM_WATER, jnp.where(is_e1, ELEM_EARTH, ELEM_AIR)))
    ).astype(jnp.uint8)
    p_flags = jnp.where(
        is_prim, prim_flags,
        jnp.where(
            is_f1, jnp.uint8(PROJ_FLAG_APPLY_IGNITE),
            jnp.where(
                is_w1, jnp.uint8(PROJ_FLAG_APPLY_WET | PROJ_FLAG_APPLY_CHILL),
                jnp.where(
                    is_w2, jnp.uint8(PROJ_FLAG_PIERCING | PROJ_FLAG_APPLY_WET),
                    jnp.where(is_e1, jnp.uint8(PROJ_FLAG_GUARD_CRACKER), jnp.uint8(PROJ_FLAG_PIERCING)),
                ),
            ),
        ),
    )
    # Auto-pitch projectile vz toward nearest alive enemy in forward aim cone (resolves plinth-vs-floor aiming)
    to_e_xy = fighters.pos[:, :2] - muzzle[:2][None, :]
    e_dist = safe_norm(to_e_xy, axis=-1)
    e_cos = jnp.sum(safe_normalize(to_e_xy, axis=-1) * dir2[None, :], axis=-1)
    e_cand = fighters.active & fighters.alive & (fighters.team != team_i) & (e_cos >= 0.7) & (e_dist >= 0.5)
    e_score = jnp.where(e_cand, e_dist, 1e6)
    best_e = jnp.argmin(e_score)
    has_pitch_target = jnp.any(e_cand)
    target_z_mid = fighters.pos[best_e, 2] + 0.85
    flight_t = jnp.maximum(e_dist[best_e] / jnp.maximum(p_spd, 1.0), 0.1)
    raw_vz = jnp.clip((target_z_mid - muzzle[2]) / flight_t, -14.0, 14.0)
    p_vz = jnp.where(has_pitch_target, raw_vz, 0.0)

    projectiles = spawn_projectile(
        projectiles,
        cond=spawns_proj,
        pos=muzzle,
        vel=jnp.array([dir2[0] * p_spd, dir2[1] * p_spd, p_vz], dtype=jnp.float32),
        radius=p_rad,
        owner_id=i.astype(jnp.int8),
        team=team_i,
        element_id=p_elem,
        ability_id=ab,
        damage=p_dmg,
        knockback=p_kb,
        ttl=p_ttl,
        flags=p_flags,
    )

    # --- 2. Single merged zone spawn (FIRE_3, WATER_3, AIR_2) ---
    is_f3 = ab == VERB_FIRE_3
    is_w3 = ab == VERB_WATER_3
    is_a2 = ab == VERB_AIR_2
    f3_clear = (fighters.cast_range_tier[i] == 0) | ~_pillar_blocks_burst(pos_i, target_pos3, pillars)
    spawns_zone = release_cond & ((is_f3 & f3_clear) | is_w3 | is_a2)
    z_rad = jnp.where(is_f3, 2.8, jnp.where(is_w3, 3.2, 3.0))
    z_h = jnp.where(is_f3, 2.5, jnp.where(is_w3, 2.4, 2.6))
    z_kind = jnp.where(is_f3, ZONE_INFERNO_TELEGRAPH, jnp.where(is_w3, ZONE_MIST, ZONE_VORTEX)).astype(jnp.uint8)
    z_elem = jnp.where(is_f3, ELEM_FIRE, jnp.where(is_w3, ELEM_WATER, ELEM_AIR)).astype(jnp.uint8)
    z_ttl = jnp.where(is_f3, 10, jnp.where(is_w3, 80, 40)).astype(jnp.int16)
    zones = spawn_zone(
        zones,
        cond=spawns_zone,
        pos=target_pos3,
        vel=jnp.zeros((2,), dtype=jnp.float32),
        radius=z_rad,
        height=z_h,
        kind=z_kind,
        element_id=z_elem,
        owner_id=i.astype(jnp.int8),
        owner_team=team_i,
        ttl=z_ttl,
        power=pwr,
    )

    # AIR_2 self/ally vertical vault when range_tier == 0
    is_self_vault = release_cond & is_a2 & (fighters.cast_range_tier[i] == 0)
    ally_dists = safe_norm(fighters.pos[:, :2] - pos_i[:2], axis=-1)
    vault_mask = is_self_vault & fighters.active & fighters.alive & (fighters.team == team_i) & (ally_dists <= 2.5) & (fighters.pos[:, 2] <= ground_height_at(fighters.pos[:, :2], config.plinth_height) + 0.35)
    fighters = fighters._replace(
        vel=fighters.vel.at[:, 2].set(jnp.where(vault_mask, jnp.float32(7.5), fighters.vel[:, 2]))
    )

    # --- 3. EARTH_2 dynamic pillar spawn & EARTH_3 self armor ---
    is_e2 = ab == VERB_EARTH_2
    is_e3 = ab == VERB_EARTH_3
    do_e2 = release_cond & is_e2
    do_e3 = release_cond & is_e3
    pillars = spawn_dynamic_pillar(pillars, cond=do_e2, xy=target_xy, owner_id=i.astype(jnp.int8), owner_team=team_i, plinth_height=config.plinth_height, arena_radius=config.arena_radius)
    events = append_event(
        events, do_e2, EVENT_PILLAR_SPAWN, i, -1, VERB_EARTH_2, 0, 0.0, target_pos3,
        record_events=record_events,
    )
    fighters = fighters._replace(
        armored_ticks=fighters.armored_ticks.at[i].set(
            jnp.where(do_e3, jnp.maximum(fighters.armored_ticks[i], jnp.int16(20)), fighters.armored_ticks[i])
        ),
        armor_reduction=fighters.armor_reduction.at[i].set(
            jnp.where(do_e3, jnp.maximum(fighters.armor_reduction[i], jnp.float32(0.40)), fighters.armor_reduction[i])
        ),
    )

    # --- 4. Single merged AoE/cone hit loop (FIRE_2, WATER_3, EARTH_2, EARTH_3, AIR_3) ---
    is_f2 = ab == VERB_FIRE_2
    is_a3 = ab == VERB_AIR_3
    any_aoe = release_cond & (is_f2 | is_w3 | is_e2 | is_e3 | is_a3)

    d_from_self = fighters.pos[:, :2] - pos_i[:2][None, :]  # (4, 2)
    dist_self = safe_norm(d_from_self, axis=-1)
    cos_self = jnp.sum(safe_normalize(d_from_self, axis=-1) * dir2[None, :], axis=-1)
    d_from_target = fighters.pos[:, :2] - target_xy[None, :]
    dist_target = safe_norm(d_from_target, axis=-1)
    grounded = fighters.pos[:, 2] <= (ground_height_at(fighters.pos[:, :2], config.plinth_height) + 0.35)
    is_enemy = (jnp.arange(MAX_FIGHTERS) != i) & (fighters.team != team_i)

    hit_f2 = is_f2 & is_enemy & (dist_self <= 5.0) & (cos_self >= 0.7071) & (jnp.abs(fighters.pos[:, 2] - pos_i[2]) <= 1.8)
    hit_w3 = is_w3 & is_enemy & (dist_target <= z_rad) & (fighters.pos[:, 2] >= target_z - FIGHTER_HEIGHT) & (fighters.pos[:, 2] <= target_z + z_h)
    hit_e2 = is_e2 & is_enemy & (dist_target <= 1.55) & (fighters.pos[:, 2] >= target_z - 0.5) & (fighters.pos[:, 2] <= target_z + DYN_PILLAR_HEIGHT + 1.0)
    hit_e3 = is_e3 & is_enemy & (dist_self <= 4.8) & grounded & (jnp.abs(fighters.pos[:, 2] - pos_i[2]) <= 1.2)
    hit_a3 = is_a3 & is_enemy & (dist_self <= 5.5) & (cos_self >= 0.5) & (jnp.abs(fighters.pos[:, 2] - pos_i[2]) <= 2.2)
    aoe_hit_mask = any_aoe & (hit_f2 | hit_w3 | hit_e2 | hit_e3 | hit_a3)

    aoe_dmg = jnp.where(is_f2, 22.0, jnp.where(is_e2, 11.0, jnp.where(is_e3, 20.0, jnp.where(is_w3, 8.0, 12.0)))) * pwr
    aoe_kb_mag = jnp.where(is_f2, 9.0, jnp.where(is_e2, 7.5, jnp.where(is_e3, 8.0, 13.5)))
    aoe_vz = jnp.where(is_f2, 0.0, jnp.where(is_e2, 4.5, jnp.where(is_e3, 6.0, 2.5)))
    aoe_elem = jnp.where(is_w3, ELEM_WATER, jnp.where(is_f2, ELEM_FIRE, jnp.where(is_e2 | is_e3, ELEM_EARTH, ELEM_AIR))).astype(jnp.uint8)
    aoe_gc = is_e3
    aoe_ign = is_f2
    aoe_kb_dirs = jnp.where(is_e2 | is_w3, d_from_target, jnp.where(is_a3, jnp.broadcast_to(dir2[None, :], (4, 2)), d_from_self))

    def aoe_body(j, carry):
        f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c = carry
        return _apply_direct_hit(
            f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c,
            hit_cond=aoe_hit_mask[j],
            src_id=i,
            dst_id=j,
            base_damage=aoe_dmg,
            knockback_dir=aoe_kb_dirs[j],
            knockback_mag=jnp.where(is_w3, 0.0, aoe_kb_mag),
            knock_up_vz=jnp.where(is_w3, 0.0, aoe_vz),
            elem_id=aoe_elem,
            ability_id=ab,
            guard_cracker=aoe_gc,
            apply_ignite=aoe_ign,
            apply_wet=jnp.bool_(False),
            apply_chill=jnp.bool_(False),
            core_params=core_params,
            record_events=record_events,
        )

    fighters, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count = jax.lax.fori_loop(
        0, MAX_FIGHTERS, aoe_body, (fighters, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count)
    )

    # --- 5. AIR_3 Tempest Gust projectile reflect + FIRESTORM boost ---
    do_a3 = release_cond & is_a3
    p_dvec = projectiles.pos[:, :2] - pos_i[:2][None, :]
    p_dist = safe_norm(p_dvec, axis=-1)
    p_cos = jnp.sum(safe_normalize(p_dvec, axis=-1) * dir2[None, :], axis=-1)
    in_gust_p = do_a3 & projectiles.active & (p_dist <= 5.5) & (p_cos >= 0.5) & (jnp.abs(projectiles.pos[:, 2] - (pos_i[2] + 0.9)) <= 2.2)
    fs_p = in_gust_p & (projectiles.element_id == ELEM_FIRE) & ((projectiles.flags & PROJ_FLAG_FIRESTORM) == 0)
    ref_p = in_gust_p & (projectiles.team != team_i)
    p_speed = safe_norm(projectiles.vel[:, :2], axis=-1)
    new_p_vxy = jnp.where(
        ref_p[:, None],
        dir2[None, :] * (p_speed[:, None] * jnp.where(fs_p[:, None], 1.25, 1.15)),
        jnp.where(fs_p[:, None], projectiles.vel[:, :2] * 1.25, projectiles.vel[:, :2]),
    )
    new_flags = jnp.where(ref_p, (projectiles.flags | jnp.uint8(PROJ_FLAG_REFLECTED)).astype(jnp.uint8), projectiles.flags)
    new_flags = jnp.where(fs_p, (new_flags | jnp.uint8(PROJ_FLAG_FIRESTORM)).astype(jnp.uint8), new_flags)
    projectiles = projectiles._replace(
        vel=projectiles.vel.at[:, :2].set(new_p_vxy),
        owner_id=jnp.where(ref_p, i.astype(jnp.int8), projectiles.owner_id),
        team=jnp.where(ref_p, team_i, projectiles.team),
        hit_bitmask=jnp.where(ref_p, jnp.uint8(0), projectiles.hit_bitmask),
        radius=jnp.where(fs_p, projectiles.radius * 1.5, projectiles.radius),
        damage=jnp.where(fs_p, projectiles.damage * 1.35, projectiles.damage),
        flags=new_flags,
    )
    any_fs_gust = jnp.any(fs_p)
    fs_idx = jnp.argmax(fs_p)
    events = append_event(
        events, any_fs_gust, EVENT_REACTION, i, -1, VERB_AIR_3, REACTION_FIRESTORM,
        projectiles.damage[fs_idx], projectiles.pos[fs_idx],
        record_events=record_events,
    )
    reactions_count = reactions_count.at[i].add(any_fs_gust.astype(jnp.int32))

    return fighters, projectiles, zones, pillars, events, damage_dealt, hit_confirm_count, reactions_count


@functools.partial(jax.jit, static_argnames=("record_events",))
def _step_jit(
    state: EnvState,
    action: Action,
    config: EnvConfig,
    record_events: bool = True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, StepInfo]:
    """JIT-compiled single-tick simulator transition."""

    dt = config.dt
    events = empty_tick_events()
    damage_dealt = jnp.zeros((MAX_FIGHTERS,), dtype=jnp.float32)
    hit_confirm_count = jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int32)
    reactions_count = jnp.zeros((MAX_FIGHTERS,), dtype=jnp.int32)

    prev_hp = state.fighters.hp
    prev_alive = state.fighters.alive
    phi_prev, has_enemy_pre = _engagement_potential(state.fighters)

    mask = get_action_mask(state)
    f = state.fighters
    projectiles = state.projectiles
    zones = state.zones
    pillars = state.pillars
    obj = state.objectives
    core = compute_core_verb_params(f.element_mask)

    # ------------------------------------------------------------------
    # Phase 1: Timer decrements & passive Energy regen
    # ------------------------------------------------------------------
    f = f._replace(
        cooldowns=jnp.maximum(0, f.cooldowns - 1).astype(jnp.int16),
        recovery_ticks=jnp.maximum(0, f.recovery_ticks - 1).astype(jnp.int16),
        guard_elapsed=jnp.where(f.guard_ticks > 0, f.guard_elapsed + 1, jnp.int16(0)).astype(jnp.int16),
        guard_ticks=jnp.maximum(0, f.guard_ticks - 1).astype(jnp.int16),
        dash_ticks=jnp.maximum(0, f.dash_ticks - 1).astype(jnp.int16),
        iframe_ticks=jnp.maximum(0, f.iframe_ticks - 1).astype(jnp.int16),
        empowered_ticks=jnp.maximum(0, f.empowered_ticks - 1).astype(jnp.int16),
        ignited_ticks=jnp.maximum(0, f.ignited_ticks - 1).astype(jnp.int16),
        ignited_dps=jnp.where(f.ignited_ticks > 1, f.ignited_dps, jnp.float32(0.0)),
        wet_ticks=jnp.maximum(0, f.wet_ticks - 1).astype(jnp.int16),
        chilled_ticks=jnp.maximum(0, f.chilled_ticks - 1).astype(jnp.int16),
        stunned_ticks=jnp.maximum(0, f.stunned_ticks - 1).astype(jnp.int16),
        armored_ticks=jnp.maximum(0, f.armored_ticks - 1).astype(jnp.int16),
        armor_reduction=jnp.where(f.armored_ticks > 1, f.armor_reduction, jnp.float32(0.0)),
        energy=jnp.where(
            f.active & f.alive,
            jnp.clip(f.energy + f.energy_regen * dt, 0.0, MAX_ENERGY),
            f.energy,
        ),
    )

    # ------------------------------------------------------------------
    # Phase 2: Sanitize actions, reactive Feint-Cancel, start verbs, advance casts
    # ------------------------------------------------------------------
    req_verb = jnp.clip(action.verb.astype(jnp.int32), 0, NUM_VERBS - 1)
    verb_ok = mask.verb[jnp.arange(MAX_FIGHTERS), req_verb]
    verb = jnp.where(verb_ok, req_verb, VERB_IDLE)

    req_move = jnp.clip(action.move.astype(jnp.int32), 0, 8)
    move_ok = mask.move[jnp.arange(MAX_FIGHTERS), req_move]
    move = jnp.where(move_ok, req_move, 0)

    req_aim = jnp.clip(action.aim.astype(jnp.int32), 0, NUM_AIM - 1)
    ref_ang, _, _ = compute_reference_bearing(f)
    aim_rad = jnp.mod(ref_ang + POLAR_AIM_OFFSETS_RAD[req_aim], TWO_PI)
    req_tier = jnp.clip(action.range_tier.astype(jnp.int32), 0, 3).astype(jnp.uint8)

    can_turn = f.active & f.alive & (f.stunned_ticks <= 0) & (f.cast_ability == 0) & (state.fighters.guard_ticks == 0)
    f = f._replace(
        aim=jnp.where(can_turn, aim_rad, f.aim),
        last_verb=verb.astype(jnp.uint8),
    )

    # Interrupt casts if stunned
    stun_interrupt = (f.cast_ability != 0) & (f.stunned_ticks > 0)
    f = f._replace(
        cast_ability=jnp.where(stun_interrupt, jnp.uint8(0), f.cast_ability),
        cast_timer=jnp.where(stun_interrupt, jnp.int16(0), f.cast_timer),
        cast_startup=jnp.where(stun_interrupt, jnp.int16(0), f.cast_startup),
    )

    # Reactive FEINT_CANCEL: GUARD_OR_CANCEL during startup ticks >= 2
    is_feint = (
        (f.cast_ability != 0)
        & (verb == VERB_GUARD_OR_CANCEL)
        & (f.cast_timer >= FEINT_MIN_STARTUP_TICK)
        & (f.cast_timer < f.cast_startup)
    )
    feint_cancels = is_feint

    def feint_body(i, carry):
        f_c, ev_c = carry
        ab_i = f_c.cast_ability[i]
        old_cd = f_c.cooldowns[i, ab_i]
        new_cd = jnp.where(is_feint[i], (old_cd // 2).astype(jnp.int16), old_cd)
        refund = 0.5 * f_c.cast_energy_spent[i]
        f_c = f_c._replace(
            cooldowns=f_c.cooldowns.at[i, ab_i].set(new_cd),
            energy=f_c.energy.at[i].set(
                jnp.where(is_feint[i], jnp.minimum(MAX_ENERGY, f_c.energy[i] + refund), f_c.energy[i])
            ),
            cast_ability=f_c.cast_ability.at[i].set(jnp.where(is_feint[i], jnp.uint8(0), f_c.cast_ability[i])),
            cast_timer=f_c.cast_timer.at[i].set(jnp.where(is_feint[i], jnp.int16(0), f_c.cast_timer[i])),
            cast_startup=f_c.cast_startup.at[i].set(jnp.where(is_feint[i], jnp.int16(0), f_c.cast_startup[i])),
            recovery_ticks=f_c.recovery_ticks.at[i].set(
                jnp.where(is_feint[i], jnp.int16(FEINT_RECOVERY_TICKS), f_c.recovery_ticks[i])
            ),
        )
        ev_c = append_event(
            ev_c, is_feint[i], EVENT_FEINT_CANCEL, i, -1, ab_i, 0, refund, f_c.pos[i],
            record_events=record_events,
        )
        return f_c, ev_c

    f, events = jax.lax.fori_loop(0, MAX_FIGHTERS, feint_body, (f, events))

    # Instant DASH verb
    is_dash = (verb == VERB_DASH) & (f.cast_ability == 0)
    move_vec = MOVE_VECS[move]
    aim_vec = jnp.stack([jnp.cos(f.aim), jnp.sin(f.aim)], axis=-1)
    chosen_dash_dir = jnp.where((move > 0)[:, None], move_vec, aim_vec)
    f = f._replace(
        energy=jnp.where(is_dash, jnp.maximum(0.0, f.energy - VERB_ENERGY_COST[VERB_DASH]), f.energy),
        cooldowns=f.cooldowns.at[:, VERB_DASH].set(
            jnp.where(is_dash, VERB_COOLDOWN_TICKS[VERB_DASH], f.cooldowns[:, VERB_DASH])
        ),
        dash_ticks=jnp.where(is_dash, jnp.int16(DASH_DURATION_TICKS), f.dash_ticks),
        dash_dir=jnp.where(is_dash[:, None], chosen_dash_dir, f.dash_dir),
        dash_speed=jnp.where(is_dash, core.dash_speed, f.dash_speed),
        dash_hit_bitmask=jnp.where(is_dash, jnp.uint8(0), f.dash_hit_bitmask),
        iframe_ticks=jnp.where(
            is_dash, jnp.maximum(f.iframe_ticks, core.dash_iframe_ticks), f.iframe_ticks
        ),
        vel=f.vel.at[:, 2].set(
            jnp.where(is_dash & (core.dash_vz > 0.0) & (f.pos[:, 2] <= ground_height_at(f.pos[:, :2], config.plinth_height) + 0.35), jnp.maximum(f.vel[:, 2], core.dash_vz), f.vel[:, 2])
        ),
        ignited_ticks=jnp.where(is_dash & core.dash_cleanse_wake, jnp.int16(0), f.ignited_ticks),
        armored_ticks=jnp.where(
            is_dash & core.dash_armored_barge,
            jnp.maximum(f.armored_ticks, jnp.int16(DASH_DURATION_TICKS)),
            f.armored_ticks,
        ),
        armor_reduction=jnp.where(
            is_dash & core.dash_armored_barge,
            jnp.maximum(f.armor_reduction, jnp.float32(0.50)),
            f.armor_reduction,
        ),
    )

    def dash_fx_body(i, carry):
        z_c, ev_c = carry
        ev_c = append_event(
            ev_c, is_dash[i], EVENT_DASH, i, -1, VERB_DASH, 0, core.dash_distance[i], f.pos[i],
            record_events=record_events,
        )
        z_c = spawn_zone(
            z_c,
            cond=is_dash[i] & core.dash_ember_trail[i],
            pos=f.pos[i],
            vel=jnp.zeros((2,), dtype=jnp.float32),
            radius=jnp.float32(1.2),
            height=jnp.float32(0.6),
            kind=jnp.uint8(ZONE_FIRE_TRAIL),
            element_id=jnp.uint8(ELEM_FIRE),
            owner_id=i.astype(jnp.int8),
            owner_team=f.team[i],
            ttl=jnp.int16(20),
            power=f.power_scale[i],
        )
        z_c = spawn_zone(
            z_c,
            cond=is_dash[i] & core.dash_cleanse_wake[i],
            pos=f.pos[i],
            vel=jnp.zeros((2,), dtype=jnp.float32),
            radius=jnp.float32(1.3),
            height=jnp.float32(0.5),
            kind=jnp.uint8(ZONE_WATER_WAKE),
            element_id=jnp.uint8(ELEM_WATER),
            owner_id=i.astype(jnp.int8),
            owner_team=f.team[i],
            ttl=jnp.int16(20),
            power=f.power_scale[i],
        )
        return z_c, ev_c

    zones, events = jax.lax.fori_loop(0, MAX_FIGHTERS, dash_fx_body, (zones, events))

    # Instant GUARD verb
    is_guard = (verb == VERB_GUARD_OR_CANCEL) & (f.cast_ability == 0) & (~is_feint)
    f = f._replace(
        energy=jnp.where(
            is_guard, jnp.maximum(0.0, f.energy - VERB_ENERGY_COST[VERB_GUARD_OR_CANCEL]), f.energy
        ),
        cooldowns=f.cooldowns.at[:, VERB_GUARD_OR_CANCEL].set(
            jnp.where(is_guard, VERB_COOLDOWN_TICKS[VERB_GUARD_OR_CANCEL], f.cooldowns[:, VERB_GUARD_OR_CANCEL])
        ),
        guard_ticks=jnp.where(is_guard, jnp.int16(GUARD_DURATION_TICKS), f.guard_ticks),
        guard_elapsed=jnp.where(is_guard, jnp.int16(0), f.guard_elapsed),
    )

    # Start castable verbs
    is_cast_start = (f.cast_ability == 0) & ((verb == VERB_PRIMARY) | (verb >= VERB_FIRE_1))
    start_cost = VERB_ENERGY_COST[verb]
    start_cd = VERB_COOLDOWN_TICKS[verb]
    start_su = VERB_STARTUP_TICKS[verb]

    def cast_start_body(i, carry):
        f_c, ev_c = carry
        v_i = verb[i]
        f_c = f_c._replace(
            energy=f_c.energy.at[i].set(jnp.where(is_cast_start[i], jnp.maximum(0.0, f_c.energy[i] - start_cost[i]), f_c.energy[i])),
            cooldowns=f_c.cooldowns.at[i, v_i].set(jnp.where(is_cast_start[i], start_cd[i], f_c.cooldowns[i, v_i])),
            cast_ability=f_c.cast_ability.at[i].set(jnp.where(is_cast_start[i], v_i.astype(jnp.uint8), f_c.cast_ability[i])),
            cast_timer=f_c.cast_timer.at[i].set(jnp.where(is_cast_start[i], jnp.int16(0), f_c.cast_timer[i])),
            cast_startup=f_c.cast_startup.at[i].set(jnp.where(is_cast_start[i], start_su[i], f_c.cast_startup[i])),
            cast_range_tier=f_c.cast_range_tier.at[i].set(jnp.where(is_cast_start[i], req_tier[i], f_c.cast_range_tier[i])),
            cast_aim=f_c.cast_aim.at[i].set(jnp.where(is_cast_start[i], f_c.aim[i], f_c.cast_aim[i])),
            cast_energy_spent=f_c.cast_energy_spent.at[i].set(
                jnp.where(is_cast_start[i], start_cost[i], f_c.cast_energy_spent[i])
            ),
        )
        ev_c = append_event(
            ev_c, is_cast_start[i], EVENT_CAST_START, i, -1, v_i, 0, 0.0, f_c.pos[i],
            record_events=record_events,
        )
        return f_c, ev_c

    f, events = jax.lax.fori_loop(0, MAX_FIGHTERS, cast_start_body, (f, events))

    # Advance active casts & release via single-traced fori_loop
    still_casting = f.cast_ability != 0
    f = f._replace(
        cast_timer=jnp.where(still_casting, (f.cast_timer + 1).astype(jnp.int16), f.cast_timer)
    )
    do_release = still_casting & (f.cast_timer >= f.cast_startup)

    _, has_target, ref_dir = compute_reference_bearing(f)
    release_dir = jnp.stack([jnp.cos(f.cast_aim), jnp.sin(f.cast_aim)], axis=-1)
    ray_hit, _ = swept_segment_circle_hit(
        f.pos[:, None, :2], f.pos[:, None, :2] + release_dir[:, None, :] * 3.0,
        pillars.pos[None, :, :2], pillars.radius[None, :],
    )
    blocked = is_outside_octagon(f.pos[:, :2] + release_dir * 1.5, arena_radius=config.arena_radius) | jnp.any(
        ray_hit & pillars.active & ~_passes_own_pillar(f.cast_ability, jnp.arange(MAX_FIGHTERS), f, pillars)
        & ((pillars.pos[:, 2] + pillars.height)[None, :] > f.pos[:, None, 2]), axis=-1
    )
    aimed_offensive = jnp.any(f.cast_ability[:, None] == jnp.array(
        [VERB_PRIMARY, VERB_FIRE_1, VERB_FIRE_2, VERB_WATER_1, VERB_WATER_2, VERB_EARTH_1, VERB_AIR_1, VERB_AIR_3], dtype=jnp.uint8), axis=-1)
    blind_cast = do_release & aimed_offensive & has_target & ((jnp.sum(release_dir * ref_dir, axis=-1) < 0.5) | blocked)

    def release_body(i, carry):
        f_c, p_c, z_c, pl_c, ev_c, dd_c, hc_c, rx_c = carry
        ab_i = f_c.cast_ability[i]
        f_c, p_c, z_c, pl_c, ev_c, dd_c, hc_c, rx_c = _release_ability_for_fighter(
            i=i, ab=ab_i, release_cond=do_release[i],
            fighters=f_c, projectiles=p_c, zones=z_c, pillars=pl_c,
            events=ev_c, damage_dealt=dd_c, hit_confirm_count=hc_c, reactions_count=rx_c,
            core_params=core, config=config, record_events=record_events,
        )
        rec = jnp.where(ab_i == VERB_PRIMARY, core.primary_recovery[i], VERB_RECOVERY_TICKS[ab_i])
        f_c = f_c._replace(
            cast_ability=f_c.cast_ability.at[i].set(jnp.where(do_release[i], jnp.uint8(0), f_c.cast_ability[i])),
            cast_timer=f_c.cast_timer.at[i].set(jnp.where(do_release[i], jnp.int16(0), f_c.cast_timer[i])),
            cast_startup=f_c.cast_startup.at[i].set(jnp.where(do_release[i], jnp.int16(0), f_c.cast_startup[i])),
            recovery_ticks=f_c.recovery_ticks.at[i].set(jnp.where(do_release[i], rec, f_c.recovery_ticks[i])),
        )
        ev_c = append_event(
            ev_c, do_release[i], EVENT_CAST_RELEASE, i, -1, ab_i, 0, 0.0, f_c.pos[i],
            record_events=record_events,
        )
        return f_c, p_c, z_c, pl_c, ev_c, dd_c, hc_c, rx_c

    f, projectiles, zones, pillars, events, damage_dealt, hit_confirm_count, reactions_count = jax.lax.fori_loop(
        0, MAX_FIGHTERS, release_body,
        (f, projectiles, zones, pillars, events, damage_dealt, hit_confirm_count, reactions_count),
    )

    # ------------------------------------------------------------------
    # Phase 3: Movement, Dash Barge, Vertical Physics & Collisions
    # ------------------------------------------------------------------
    slow_mult = jnp.where(f.chilled_ticks > 0, 0.55, 1.0)
    guard_mult = jnp.where(f.guard_ticks > 0, 0.55, 1.0)
    walk_vel = MOVE_VECS[move] * (BASE_MOVE_SPEED * slow_mult * guard_mult)[:, None]

    damped_kb = f.vel[:, :2] * 0.72
    desired_vxy = jnp.where(
        (f.dash_ticks > 0)[:, None],
        f.dash_dir * f.dash_speed[:, None],
        jnp.where(
            (f.active & f.alive & (f.stunned_ticks <= 0))[:, None],
            damped_kb + walk_vel * 0.28,
            damped_kb,
        ),
    )
    f = f._replace(vel=f.vel.at[:, :2].set(desired_vxy))

    new_xy = clamp_to_octagon(f.pos[:, :2] + f.vel[:, :2] * dt, margin=FIGHTER_RADIUS, arena_radius=config.arena_radius)
    new_pos = f.pos.at[:, :2].set(new_xy)
    new_pos, new_vel = integrate_fighter_vertical(new_pos, f.vel, dt, config.gravity, config.plinth_height)

    new_pos, new_vel, wall_slammed = resolve_fighter_pillar_collisions(
        new_pos, new_vel, f.active & f.alive, pillars, config.arena_radius
    )
    # Only knockback slams (not voluntary dashes) trigger wall-slam stun
    wall_slammed = wall_slammed & (f.dash_ticks <= 0)
    new_pos = resolve_fighter_fighter_collisions(new_pos, f.active & f.alive, config.arena_radius)
    f = f._replace(
        pos=new_pos,
        vel=new_vel,
        stunned_ticks=jnp.where(wall_slammed, jnp.maximum(f.stunned_ticks, jnp.int16(12)), f.stunned_ticks),
        hp=jnp.where(wall_slammed, jnp.maximum(0.0, f.hp - 8.0), f.hp),
    )

    # Earth Quake Lunge armored barge contact (1 hit per target per dash via dash_hit_bitmask)
    is_barger = f.active & f.alive & (f.dash_ticks > 0) & core.dash_armored_barge  # (4,)
    b_diff = f.pos[None, :, :2] - f.pos[:, None, :2]  # (4, 4, 2) [src, dst]
    b_dist = safe_norm(b_diff, axis=-1)
    b_zdiff = jnp.abs(f.pos[None, :, 2] - f.pos[:, None, 2])
    b_bit_j = (jnp.uint8(1) << jnp.arange(MAX_FIGHTERS, dtype=jnp.uint8))[None, :]
    b_not_hit = (f.dash_hit_bitmask[:, None] & b_bit_j) == 0
    barge_mat = (
        is_barger[:, None]
        & b_not_hit
        & (f.team[:, None] != f.team[None, :])
        & (b_dist <= (2.0 * FIGHTER_RADIUS + 0.35))
        & (b_zdiff < 1.2)
    )  # (4, 4)

    def barge_body(j, carry):
        f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c = carry
        any_b = jnp.any(barge_mat[:, j])
        src_b = jnp.argmax(barge_mat[:, j])
        f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c = _apply_direct_hit(
            f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c,
            hit_cond=any_b, src_id=src_b, dst_id=j,
            base_damage=6.0 * f_c.power_scale[src_b],
            knockback_dir=f_c.dash_dir[src_b], knockback_mag=jnp.float32(9.0),
            knock_up_vz=jnp.float32(0.0), elem_id=jnp.uint8(ELEM_EARTH),
            ability_id=jnp.uint8(VERB_DASH), guard_cracker=jnp.bool_(True),
            apply_ignite=jnp.bool_(False), apply_wet=jnp.bool_(False),
            apply_chill=jnp.bool_(False), core_params=core,
            record_events=record_events,
        )
        bit_j_u8 = (jnp.uint8(1) << j.astype(jnp.uint8)).astype(jnp.uint8)
        f_c = f_c._replace(
            dash_hit_bitmask=f_c.dash_hit_bitmask.at[src_b].set(
                jnp.where(any_b, (f_c.dash_hit_bitmask[src_b] | bit_j_u8).astype(jnp.uint8), f_c.dash_hit_bitmask[src_b])
            )
        )
        return f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c

    f, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count = jax.lax.fori_loop(
        0, MAX_FIGHTERS, barge_body, (f, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count)
    )

    # ------------------------------------------------------------------
    # Phase 4: Swept-Segment Projectile Advancement & Collisions
    # ------------------------------------------------------------------
    p_old = projectiles.pos
    p_new = p_old + projectiles.vel * dt

    hit_pp, t_pp = swept_segment_cylinder_3d(
        p_old[:, None, :],
        p_new[:, None, :],
        pillars.pos[None, :, :],
        pillars.radius[None, :],
        pillars.height[None, :],
        projectiles.radius[:, None],
        2.0 * projectiles.radius[:, None],
    )
    pass_own = _passes_own_pillar(projectiles.ability_id, projectiles.owner_id, f, pillars)
    valid_pp = projectiles.active[:, None] & pillars.active & hit_pp & ~pass_own
    any_pp = jnp.any(valid_pp, axis=1)
    t_pp_masked = jnp.where(valid_pp, t_pp, 2.0)
    first_pillar = jnp.argmin(t_pp_masked, axis=1)

    t_pillar_stop = jnp.where(any_pp, jnp.min(t_pp_masked, axis=1), 1.0)
    incoming_team = projectiles.team

    hit_pf, t_pf = swept_segment_cylinder_3d(
        p_old[:, None, :],
        p_new[:, None, :],
        f.pos[None, :, :],
        jnp.full((1, MAX_FIGHTERS), FIGHTER_RADIUS, dtype=jnp.float32),
        jnp.full((1, MAX_FIGHTERS), FIGHTER_HEIGHT, dtype=jnp.float32),
        projectiles.radius[:, None],
        2.0 * projectiles.radius[:, None],
    )
    bit_j = (jnp.uint8(1) << jnp.arange(MAX_FIGHTERS, dtype=jnp.uint8))[None, :]
    not_already_hit = (projectiles.hit_bitmask[:, None] & bit_j) == 0
    valid_pf = (
        projectiles.active[:, None]
        & f.active[None, :]
        & f.alive[None, :]
        & (projectiles.team[:, None] != f.team[None, :])
        & (f.iframe_ticks[None, :] <= 0)
        & not_already_hit
        & hit_pf
        & (t_pf <= t_pillar_stop[:, None] + 1e-4)
    )

    def projectile_contact(carry):
        f_i, p_i, z_i, ev_i, dd_i, hc_i, rx_i, times = carry
        contact = jnp.argmin(times)
        p_idx, j = contact // MAX_FIGHTERS, contact % MAX_FIGHTERS
        p_vel_xy = p_i.vel[p_idx, :2]
        p_owner = jnp.clip(p_i.owner_id[p_idx], 0, 3)

        dst_aim_vec = jnp.array([jnp.cos(f_i.aim[j]), jnp.sin(f_i.aim[j])], dtype=jnp.float32)
        in_parry_arc = _in_guard_arc(dst_aim_vec, safe_normalize(p_vel_xy), core.guard_omnidirectional[j])
        is_parry = (
            (f_i.guard_ticks[j] > 0)
            & (f_i.guard_elapsed[j] < AIR_PARRY_WINDOW_TICKS)
            & core.guard_can_parry[j]
            & in_parry_arc
        )

        spd = safe_norm(p_vel_xy)
        deflected_vxy = dst_aim_vec * (spd * 1.15)
        contact_pos = p_old[p_idx] + t_pf[p_idx, j] * (p_new[p_idx] - p_old[p_idx])
        p_i = p_i._replace(
            pos=p_i.pos.at[p_idx].set(jnp.where(is_parry, contact_pos, p_i.pos[p_idx])),
            vel=p_i.vel.at[p_idx, :2].set(jnp.where(is_parry, deflected_vxy, p_i.vel[p_idx, :2])),
            owner_id=p_i.owner_id.at[p_idx].set(jnp.where(is_parry, j.astype(jnp.int8), p_i.owner_id[p_idx])),
            team=p_i.team.at[p_idx].set(jnp.where(is_parry, f_i.team[j], p_i.team[p_idx])),
            hit_bitmask=p_i.hit_bitmask.at[p_idx].set(jnp.where(is_parry, jnp.uint8(0), p_i.hit_bitmask[p_idx])),
            flags=p_i.flags.at[p_idx].set(
                jnp.where(is_parry, (p_i.flags[p_idx] | jnp.uint8(PROJ_FLAG_REFLECTED)).astype(jnp.uint8), p_i.flags[p_idx])
            ),
        )
        do_dmg_j = ~is_parry
        p_flags = p_i.flags[p_idx]
        confirms_before = hc_i[p_owner]
        f_i, p_i, z_i, ev_i, dd_i, hc_i, rx_i = _apply_direct_hit(
            f_i, p_i, z_i, ev_i, dd_i, hc_i, rx_i,
            hit_cond=do_dmg_j, src_id=p_owner, dst_id=j,
            base_damage=p_i.damage[p_idx], knockback_dir=p_vel_xy,
            knockback_mag=p_i.knockback[p_idx], knock_up_vz=jnp.float32(0.0),
            elem_id=p_i.element_id[p_idx], ability_id=p_i.ability_id[p_idx],
            guard_cracker=(p_flags & PROJ_FLAG_GUARD_CRACKER) != 0,
            apply_ignite=(p_flags & PROJ_FLAG_APPLY_IGNITE) != 0,
            apply_wet=(p_flags & PROJ_FLAG_APPLY_WET) != 0,
            apply_chill=(p_flags & PROJ_FLAG_APPLY_CHILL) != 0,
            core_params=core,
            record_events=record_events,
            parried=is_parry,
        )
        heal = (
            (hc_i[p_owner] > confirms_before) & (p_i.ability_id[p_idx] == VERB_WATER_2)
            & ((p_flags & PROJ_FLAG_REFLECTED) == 0) & ((p_i.hit_bitmask[p_idx] & WAVE_HEAL_SPENT) == 0)
            & f_i.active[p_owner] & f_i.alive[p_owner] & (f_i.hp[p_owner] > 0.0)
        )
        near_caster = jnp.sum((f_i.pos[:, :2] - f_i.pos[p_owner, :2])**2, axis=-1) <= 4.5**2
        recipients = near_caster & f_i.active & f_i.alive & (f_i.hp > 0.0) & (f_i.team == f_i.team[p_owner])
        heal_hp = jnp.minimum(f_i.max_hp, f_i.hp + (8.0 / 13.0) * p_i.damage[p_idx])
        e_gain = jnp.where(
            do_dmg_j & ((p_flags & PROJ_FLAG_ENERGY_ON_HIT) != 0),
            core.primary_energy_gain[p_owner],
            0.0,
        )
        f_i = f_i._replace(
            energy=f_i.energy.at[p_owner].set(jnp.minimum(MAX_ENERGY, f_i.energy[p_owner] + e_gain)),
            hp=jnp.where(heal & recipients, heal_hp, f_i.hp),
        )
        is_pierce = (p_flags & PROJ_FLAG_PIERCING) != 0
        bit_mask_j = (jnp.uint8(1) << j.astype(jnp.uint8)).astype(jnp.uint8)
        hit_bits = jnp.where(do_dmg_j, bit_mask_j, jnp.uint8(0)) | jnp.where(heal, jnp.uint8(WAVE_HEAL_SPENT), jnp.uint8(0))
        p_i = p_i._replace(
            hit_bitmask=p_i.hit_bitmask.at[p_idx].set(p_i.hit_bitmask[p_idx] | hit_bits),
            active=p_i.active.at[p_idx].set(
                jnp.where(do_dmg_j & (~is_pierce), False, p_i.active[p_idx])
            ),
        )
        times = times.at[p_idx, j].set(jnp.inf)
        times = times.at[p_idx].set(jnp.where(is_parry | ~is_pierce, jnp.inf, times[p_idx]))
        times = jnp.where(f_i.hp > 0.0, times, jnp.inf)
        return f_i, p_i, z_i, ev_i, dd_i, hc_i, rx_i, times

    # Each iteration removes at least one of the fixed 32 x 4 swept contacts.
    contact_times = jnp.where(valid_pf & (f.hp > 0.0), t_pf, jnp.inf)
    f, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count, _ = jax.lax.while_loop(
        lambda carry: jnp.any(jnp.isfinite(carry[-1])), projectile_contact,
        (f, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count, contact_times),
    )

    any_pp = any_pp & projectiles.active & (projectiles.team == incoming_team)

    def pillar_impact(pl_idx, carry):
        pl, z, ev, rx = carry
        hits = any_pp & (first_pillar == pl_idx)
        fire = hits & (projectiles.element_id == ELEM_FIRE)
        friendly_fireball = fire & (projectiles.team == pl.owner_team[pl_idx]) & (projectiles.ability_id == VERB_FIRE_1)
        hp = jnp.maximum(0.0, pl.hp[pl_idx] - jnp.sum(jnp.where(hits, projectiles.damage, 0.0)))
        lethal = jnp.any(hits) & (hp <= 0.0)
        instant_melt = jnp.any(friendly_fireball)
        melt = instant_melt | (lethal & jnp.any(fire))
        source_hits = jnp.where(instant_melt, friendly_fireball, jnp.where(melt, fire, hits))
        p_idx = jnp.argmax(source_hits)
        src = projectiles.owner_id[p_idx]
        ability = projectiles.ability_id[p_idx]
        pl, z, ev, rx = trigger_pillar_magma_fracture(
            pl, z, ev, pl_idx, melt, src, projectiles.team[p_idx], ability, f.power_scale[src], rx,
            record_events=record_events,
        )
        pl = pl._replace(
            hp=pl.hp.at[pl_idx].set(jnp.where(melt, 0.0, hp)),
            active=pl.active.at[pl_idx].set(pl.active[pl_idx] & ~lethal),
        )
        ev = append_event(ev, lethal & ~melt, EVENT_PILLAR_BREAK, src, -1, ability, 0, 0.0,
                          pl.pos[pl_idx], record_events=record_events)
        return pl, z, ev, rx

    pillars, zones, events, reactions_count = jax.lax.fori_loop(
        STATIC_PILLAR_COUNT, MAX_PILLARS, pillar_impact, (pillars, zones, events, reactions_count)
    )

    p_ttl_next = (projectiles.ttl - 1).astype(jnp.int16)
    p_new = jnp.where((projectiles.team == incoming_team)[:, None], p_new, projectiles.pos)
    p_out = is_outside_octagon(p_new[:, :2], margin=0.0, arena_radius=config.arena_radius)
    p_alive_next = projectiles.active & (~any_pp) & (p_ttl_next > 0) & (~p_out)
    projectiles = projectiles._replace(
        pos=jnp.where(p_alive_next[:, None], p_new, projectiles.pos),
        ttl=jnp.where(p_alive_next, p_ttl_next, jnp.int16(0)),
        active=p_alive_next,
    )

    # ------------------------------------------------------------------
    # Phase 5: Zones, World Reactions, DoTs, Shrine & Overtime Storm
    # ------------------------------------------------------------------
    z_xy_next = clamp_to_octagon(zones.pos[:, :2] + zones.vel * dt, margin=1.0, arena_radius=config.arena_radius)
    zones = zones._replace(
        pos=zones.pos.at[:, :2].set(jnp.where(zones.active[:, None], z_xy_next, zones.pos[:, :2]))
    )

    f, projectiles, zones, events, reactions_count = process_world_element_reactions(
        f, projectiles, zones, pillars, events, reactions_count, record_events=record_events
    )

    # Inferno Drop delayed detonations (ttl <= 1): at most MAX_FIGHTERS can detonate per tick
    detonate_mask = zones.active & (zones.kind == ZONE_INFERNO_TELEGRAPH) & (zones.ttl <= 1)
    _, det_idx = jax.lax.top_k(detonate_mask.astype(jnp.int32), k=MAX_FIGHTERS)

    def inferno_zone_body(slot_i, carry):
        f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c = carry
        z_idx = det_idx[slot_i]
        is_det = detonate_mask[z_idx]
        det_pos = z_c.pos[z_idx]
        det_src = jnp.clip(z_c.owner_id[z_idx], 0, 3)
        det_team = z_c.owner_team[z_idx]
        det_pwr = z_c.power[z_idx]
        det_rad = z_c.radius[z_idx]
        blocked_by_pillar = _pillar_blocks_burst(det_pos, f_c.pos, pillars)

        def inferno_target_body(j, t_carry):
            f_t, p_t, z_t, ev_t, dd_t, hc_t, rx_t = t_carry
            d_vec = f_t.pos[j, :2] - det_pos[:2]
            dist = safe_norm(d_vec)
            hit_inf = is_det & ~blocked_by_pillar[j] & (f_t.team[j] != det_team) & (dist <= det_rad) & (f_t.pos[j, 2] >= det_pos[2] - 0.5) & (f_t.pos[j, 2] <= det_pos[2] + z_c.height[z_idx] + 0.5)
            return _apply_direct_hit(
                f_t, p_t, z_t, ev_t, dd_t, hc_t, rx_t,
                hit_cond=hit_inf, src_id=det_src, dst_id=j,
                base_damage=24.0 * det_pwr, knockback_dir=d_vec,
                knockback_mag=jnp.float32(6.5), knock_up_vz=jnp.float32(6.5),
                elem_id=jnp.uint8(ELEM_FIRE), ability_id=jnp.uint8(VERB_FIRE_3),
                guard_cracker=jnp.bool_(False), apply_ignite=jnp.bool_(True),
                apply_wet=jnp.bool_(False), apply_chill=jnp.bool_(False),
                core_params=core, record_events=record_events,
            )

        return jax.lax.fori_loop(
            0, MAX_FIGHTERS, inferno_target_body, (f_c, p_c, z_c, ev_c, dd_c, hc_c, rx_c)
        )

    f, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count = jax.lax.fori_loop(
        0, MAX_FIGHTERS, inferno_zone_body, (f, projectiles, zones, events, damage_dealt, hit_confirm_count, reactions_count)
    )

    # Per-tick zone effects on fighters: (4, 16)
    zf_diff = f.pos[:, None, :2] - zones.pos[None, :, :2]
    zf_dist = safe_norm(zf_diff, axis=-1)
    in_zone = (
        (f.active & f.alive)[:, None]
        & zones.active[None, :]
        & (zf_dist <= zones.radius[None, :])
        & (f.pos[:, None, 2] <= (zones.pos[None, :, 2] + zones.height[None, :]))
    )
    enemy_zone = in_zone & (f.team[:, None] != zones.owner_team[None, :])

    in_fire_trail = jnp.any(enemy_zone & (zones.kind[None, :] == ZONE_FIRE_TRAIL), axis=1)
    in_molten = jnp.any(enemy_zone & (zones.kind[None, :] == ZONE_MOLTEN), axis=1)
    in_water_wake = jnp.any(enemy_zone & (zones.kind[None, :] == ZONE_WATER_WAKE), axis=1)
    in_mist = jnp.any(enemy_zone & (zones.kind[None, :] == ZONE_MIST), axis=1)
    in_dust_devil = jnp.any(enemy_zone & (zones.kind[None, :] == ZONE_DUST_DEVIL), axis=1)

    slot_ids = jnp.arange(MAX_FIGHTERS, dtype=jnp.int8)[None, :]

    def _zone_attr(
        kind_id: int, cond: jnp.ndarray, dmg_val: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        match = enemy_zone & (zones.kind[None, :] == kind_id)
        src_id = zones.owner_id[jnp.argmax(match, axis=1)]
        credit = jnp.sum(
            jnp.where(
                (src_id[:, None] == slot_ids) & (src_id[:, None] >= 0) & cond[:, None],
                dmg_val[:, None],
                jnp.float32(0.0),
            ),
            axis=0,
        )
        return src_id, credit

    ft_dmg = jnp.where(in_fire_trail, jnp.float32(6.0) * dt, jnp.float32(0.0))
    molten_dmg = jnp.where(in_molten, jnp.float32(12.0) * dt, jnp.float32(0.0))
    dd_dmg = jnp.where(in_dust_devil, jnp.float32(5.0) * dt, jnp.float32(0.0))
    fire_trail_src, ft_credit = _zone_attr(ZONE_FIRE_TRAIL, in_fire_trail, ft_dmg)
    _, molten_credit = _zone_attr(ZONE_MOLTEN, in_molten, molten_dmg)
    _, dd_credit = _zone_attr(ZONE_DUST_DEVIL, in_dust_devil, dd_dmg)
    zone_dot = ft_dmg + molten_dmg + dd_dmg
    damage_dealt = damage_dealt + ft_credit + molten_credit + dd_credit

    in_vortex = enemy_zone & (zones.kind[None, :] == ZONE_VORTEX)
    pull_dir = -safe_normalize(zf_diff, axis=-1)
    vortex_pull = jnp.sum(jnp.where(in_vortex[:, :, None], pull_dir * 45.0 * dt, 0.0), axis=1)

    f = f._replace(
        hp=jnp.maximum(0.0, f.hp - zone_dot),
        vel=f.vel.at[:, :2].add(vortex_pull),
        ignited_ticks=jnp.where(in_fire_trail, jnp.maximum(f.ignited_ticks, jnp.int16(25)), f.ignited_ticks),
        ignited_dps=jnp.where(in_fire_trail, jnp.maximum(f.ignited_dps, jnp.float32(4.0)), f.ignited_dps),
        ignited_src=jnp.where(in_fire_trail, fire_trail_src, f.ignited_src),
        armored_ticks=jnp.where(in_molten, jnp.int16(0), f.armored_ticks),
        armor_reduction=jnp.where(in_molten, jnp.float32(0.0), f.armor_reduction),
        wet_ticks=jnp.where(in_water_wake | in_mist, jnp.maximum(f.wet_ticks, jnp.int16(25)), f.wet_ticks),
        chilled_ticks=jnp.where(in_mist, jnp.maximum(f.chilled_ticks, jnp.int16(25)), f.chilled_ticks),
        cast_ability=jnp.where(in_dust_devil, jnp.uint8(0), f.cast_ability),
        cast_timer=jnp.where(in_dust_devil, jnp.int16(0), f.cast_timer),
    )

    is_dd = zones.active & (zones.kind == ZONE_DUST_DEVIL)
    zp_diff = projectiles.pos[:, None, :2] - zones.pos[None, :, :2]  # (32, 16, 2)
    zp_dist = safe_norm(zp_diff, axis=-1)
    # Only deflect light enemy projectiles moving inward (dot < 0) so they cleanly bounce away once
    moving_inward = jnp.sum(projectiles.vel[:, None, :2] * zp_diff, axis=-1) < 0.0
    dd_deflect = jnp.any(
        projectiles.active[:, None]
        & is_dd[None, :]
        & (projectiles.team[:, None] != zones.owner_team[None, :])
        & (projectiles.radius[:, None] <= 0.45)
        & (zp_dist <= zones.radius[None, :])
        & moving_inward,
        axis=1,
    )
    projectiles = projectiles._replace(
        vel=jnp.where(dd_deflect[:, None], -projectiles.vel, projectiles.vel),
        flags=jnp.where(
            dd_deflect,
            (projectiles.flags | jnp.uint8(PROJ_FLAG_REFLECTED)).astype(jnp.uint8),
            projectiles.flags,
        ),
    )

    z_ttl_next = (zones.ttl - 1).astype(jnp.int16)
    zones = zones._replace(
        active=zones.active & (z_ttl_next > 0),
        ttl=jnp.maximum(0, z_ttl_next).astype(jnp.int16),
    )
    pl_ttl_next = jnp.where(pillars.is_static, pillars.ttl, (pillars.ttl - 1).astype(jnp.int16))
    pillars = pillars._replace(
        active=pillars.active & (pillars.is_static | (pl_ttl_next > 0)),
        ttl=jnp.maximum(0, pl_ttl_next).astype(jnp.int16),
    )

    ign_dmg = jnp.where(f.active & f.alive & (f.ignited_ticks > 0), f.ignited_dps * dt, 0.0)
    f = f._replace(hp=jnp.maximum(0.0, f.hp - ign_dmg))
    ign_credit = jnp.sum(
        jnp.where(
            (f.ignited_src[:, None] == slot_ids) & (f.ignited_src[:, None] >= 0),
            ign_dmg[:, None],
            jnp.float32(0.0),
        ),
        axis=0,
    )
    damage_dealt = damage_dealt + ign_credit

    # Central Spirit Shrine
    next_tick = state.tick + 1
    shrine_xy = jnp.array(SHRINE_POS, dtype=jnp.float32)
    dist_shrine = safe_norm(f.pos[:, :2] - shrine_xy[None, :], axis=-1)
    on_shrine = f.active & f.alive & (dist_shrine <= SHRINE_RADIUS)
    t0_on = jnp.any(on_shrine & (f.team == 0))
    t1_on = jnp.any(on_shrine & (f.team == 1))
    uncontested_t0 = obj.shrine_active & t0_on & (~t1_on)
    uncontested_t1 = obj.shrine_active & t1_on & (~t0_on)
    uncontested = uncontested_t0 | uncontested_t1
    holder_team = jnp.where(uncontested_t0, jnp.int8(0), jnp.where(uncontested_t1, jnp.int8(1), jnp.int8(-1)))

    same_holder = (holder_team == obj.shrine_team) | (obj.shrine_team < 0)
    step_prog = 1.0 / jnp.maximum(config.shrine_hold_ticks.astype(jnp.float32), 1.0)
    prog_next = jnp.where(
        uncontested,
        jnp.where(same_holder, obj.shrine_progress + step_prog, step_prog),
        jnp.where(t0_on & t1_on, obj.shrine_progress, jnp.maximum(0.0, obj.shrine_progress - 0.5 * step_prog)),
    )
    team_next = jnp.where(uncontested, holder_team, jnp.where(prog_next <= 0.0, jnp.int8(-1), obj.shrine_team))
    captured = obj.shrine_active & (prog_next >= 1.0) & (team_next >= 0)
    shrine_captured_by = jnp.where(captured, team_next, jnp.int8(-1))

    cap_buff = captured & f.active & f.alive & (f.team == team_next)
    f = f._replace(
        energy=jnp.where(cap_buff, jnp.minimum(MAX_ENERGY, f.energy + config.shrine_energy_bonus), f.energy),
        hp=jnp.where(
            cap_buff,
            jnp.minimum(f.max_hp, f.hp + f.max_hp * config.shrine_heal_frac),
            f.hp,
        ),
        empowered_ticks=jnp.where(
            cap_buff,
            jnp.maximum(f.empowered_ticks, config.shrine_empower_ticks.astype(jnp.int16)),
            f.empowered_ticks,
        ),
    )
    events = append_event(
        events, captured, EVENT_SHRINE_CAPTURE, team_next, -1, 0, 0, config.shrine_energy_bonus,
        jnp.array([SHRINE_POS[0], SHRINE_POS[1], 0.0], dtype=jnp.float32),
        record_events=record_events,
    )

    respawn_dec = jnp.maximum(0, obj.shrine_respawn_ticks - 1).astype(jnp.int16)
    shrine_activates_now = (~obj.shrine_active) & (respawn_dec <= 0)
    new_shrine_active = jnp.where(captured, False, obj.shrine_active | shrine_activates_now)
    new_shrine_respawn = jnp.where(
        captured, config.shrine_respawn_ticks.astype(jnp.int16), respawn_dec
    )
    new_shrine_prog = jnp.where(captured | (~new_shrine_active), jnp.float32(0.0), jnp.clip(prog_next, 0.0, 1.0))
    new_shrine_team = jnp.where(captured | (~new_shrine_active), jnp.int8(-1), team_next)

    # Overtime Shrinking Storm
    storm_active = next_tick >= config.storm_start_tick
    storm_span = jnp.maximum((config.storm_end_tick - config.storm_start_tick).astype(jnp.float32), 1.0)
    storm_t = jnp.clip((next_tick - config.storm_start_tick).astype(jnp.float32) / storm_span, 0.0, 1.0)
    storm_radius = config.storm_start_radius + storm_t * (config.storm_end_radius - config.storm_start_radius)
    dist_center = safe_norm(f.pos[:, :2], axis=-1)
    in_storm = storm_active & f.active & f.alive & (dist_center > storm_radius)
    storm_dps_frac = 0.04 + 0.08 * storm_t
    storm_dmg = jnp.where(in_storm, f.max_hp * storm_dps_frac * dt, 0.0)
    pre_storm_hp = f.hp
    f = f._replace(hp=jnp.maximum(0.0, f.hp - storm_dmg))
    actual_storm_dmg = pre_storm_hp - f.hp

    obj = ObjectiveState(
        shrine_active=new_shrine_active,
        shrine_progress=new_shrine_prog,
        shrine_team=new_shrine_team,
        shrine_respawn_ticks=new_shrine_respawn,
        storm_active=storm_active,
        storm_radius=storm_radius,
    )

    # ------------------------------------------------------------------
    # Phase 6: KOs, LoS & Ghost Update, Win Condition, Shaped Rewards
    # ------------------------------------------------------------------
    newly_ko = f.active & f.alive & (f.hp <= 0.0)
    f = f._replace(alive=f.alive & (~newly_ko))
    events = jax.lax.fori_loop(
        0, MAX_FIGHTERS,
        lambda i, ev: append_event(
            ev, newly_ko[i], EVENT_KO, -1, i, 0, 0, 0.0, f.pos[i],
            record_events=record_events,
        ),
        events,
    )

    new_los = compute_los_matrix(f, pillars, zones)
    same_team = f.team[:, None] == f.team[None, :]
    obs_vis = same_team | new_los
    new_last_seen_pos = jnp.where(obs_vis[:, :, None], f.pos[None, :, :], f.last_seen_pos)
    new_last_seen_age = jnp.where(
        obs_vis, jnp.int16(0), jnp.minimum(f.last_seen_age + 1, jnp.int16(200))
    ).astype(jnp.int16)
    f = f._replace(
        los_mask=new_los,
        last_seen_pos=new_last_seen_pos,
        last_seen_age=new_last_seen_age,
    )

    t0_alive = jnp.any(f.active & f.alive & (f.team == 0))
    t1_alive = jnp.any(f.active & f.alive & (f.team == 1))
    ko_done = (~t0_alive) | (~t1_alive)
    time_done = next_tick >= config.max_ticks
    done_now = ko_done | time_done

    t0_hp_frac = jnp.sum(jnp.where(f.active & (f.team == 0), f.hp, 0.0)) / jnp.maximum(
        jnp.sum(jnp.where(f.active & (f.team == 0), f.max_hp, 0.0)), 1.0
    )
    t1_hp_frac = jnp.sum(jnp.where(f.active & (f.team == 1), f.hp, 0.0)) / jnp.maximum(
        jnp.sum(jnp.where(f.active & (f.team == 1), f.max_hp, 0.0)), 1.0
    )

    ko_winner = jnp.where(t0_alive & (~t1_alive), jnp.int8(0), jnp.where(t1_alive & (~t0_alive), jnp.int8(1), jnp.int8(-1)))
    time_winner = jnp.where(
        t0_hp_frac > t1_hp_frac + 1e-4,
        jnp.int8(0),
        jnp.where(t1_hp_frac > t0_hp_frac + 1e-4, jnp.int8(1), jnp.int8(-1)),
    )
    winner_team = jnp.where(ko_done, ko_winner, jnp.where(time_done, time_winner, jnp.int8(-1)))
    win_reason = jnp.where(
        ko_done,
        jnp.where(ko_winner >= 0, jnp.uint8(WIN_REASON_KO), jnp.uint8(WIN_REASON_DRAW)),
        jnp.where(
            time_done,
            jnp.where(time_winner >= 0, jnp.uint8(WIN_REASON_TIMEOUT_HP), jnp.uint8(WIN_REASON_DRAW)),
            jnp.uint8(WIN_REASON_ONGOING),
        ),
    )

    combat_hp_delta = (f.hp + actual_storm_dmg) - prev_hp
    t0_max = jnp.sum(jnp.where(f.active & (f.team == 0), f.max_hp, 0.0))
    t1_max = jnp.sum(jnp.where(f.active & (f.team == 1), f.max_hp, 0.0))
    t0_delta = jnp.sum(jnp.where(f.active & (f.team == 0), combat_hp_delta, 0.0)) / jnp.maximum(t0_max, 1e-6)
    t1_delta = jnp.sum(jnp.where(f.active & (f.team == 1), combat_hp_delta, 0.0)) / jnp.maximum(t1_max, 1e-6)
    hp_rew = jnp.where(f.team == 0, t0_delta - t1_delta, t1_delta - t0_delta) * config.reward_hp_delta_scale
    phi_next, has_enemy_post = _engagement_potential(f)
    engage_rew = jnp.where(prev_alive & (~state.done) & (~done_now) & has_enemy_pre & has_enemy_post,
                           config.reward_engage_shaping * (phi_next - phi_prev), 0.0)
    t0_enemy_ko = jnp.sum(newly_ko & (f.team == 1)).astype(jnp.float32)
    t1_enemy_ko = jnp.sum(newly_ko & (f.team == 0)).astype(jnp.float32)
    ko_rew = jnp.where(f.team == 0, t0_enemy_ko - t1_enemy_ko, t1_enemy_ko - t0_enemy_ko) * config.reward_ko_bonus
    win_rew = jnp.where(
        done_now & (winner_team >= 0),
        jnp.where(f.team == winner_team, config.reward_win_bonus, -config.reward_win_bonus),
        0.0,
    )
    shrine_rew = jnp.where(
        shrine_captured_by >= 0,
        jnp.where(f.team == shrine_captured_by, config.reward_shrine_bonus, -0.5 * config.reward_shrine_bonus),
        0.0,
    )
    rewards = (
        hp_rew
        - 0.5 * actual_storm_dmg / jnp.maximum(f.max_hp, 1.0)
        + engage_rew
        + hit_confirm_count.astype(jnp.float32) * config.reward_hit_confirm
        - blind_cast.astype(jnp.float32) * config.reward_blind_cast_penalty
        + jnp.where(done_now & (winner_team < 0), config.reward_draw_penalty, 0.0)
        + reactions_count.astype(jnp.float32) * config.reward_reaction_bonus
        + ko_rew
        + shrine_rew
        + win_rew
    )
    rewards = jnp.where(f.active & prev_alive & (~state.done), rewards, 0.0)

    next_state = EnvState(
        tick=next_tick,
        done=done_now,
        winner_team=winner_team,
        win_reason=win_reason,
        rng_key=jax.random.fold_in(state.rng_key, next_tick),
        fighters=f,
        projectiles=projectiles,
        zones=zones,
        pillars=pillars,
        objectives=obj,
    )

    final_state = jax.tree.map(lambda old, new: jnp.where(state.done, old, new), state, next_state)
    info = StepInfo(
        events=events._replace(valid=events.valid & (~state.done)),
        damage_dealt=jnp.where(state.done, 0.0, damage_dealt),
        reactions_triggered=jnp.where(state.done, 0, reactions_count),
        shrine_captured_by=jnp.where(state.done, jnp.int8(-1), shrine_captured_by),
        feint_cancels=jnp.where(state.done, False, feint_cancels),
    )
    return final_state, rewards, final_state.done, info


def step(
    state: EnvState,
    action: Action,
    config: EnvConfig | None = None,
    *,
    record_events: bool = True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, StepInfo]:
    """Advance the Kinetix arena by one 20 Hz tick (dt = 0.05s)."""
    if config is None:
        config = default_config()
    return _step_jit(state, action, _typed_config(config), record_events=record_events)

