"""All 6 pairwise Cross-Element Reactions & entity pool spawn helpers (pure branchless JAX)."""

from __future__ import annotations

import functools

import jax.numpy as jnp

from kinetix.sim.arena import clamp_to_octagon, ground_height_at
from kinetix.sim.config import (
    DYN_PILLAR_HEIGHT,
    DYN_PILLAR_HP,
    DYN_PILLAR_RADIUS,
    DYN_PILLAR_TTL,
    ELEM_AIR,
    ELEM_EARTH,
    ELEM_FIRE,
    ELEM_WATER,
    EPS,
    EVENT_PILLAR_BREAK,
    EVENT_REACTION,
    MAX_PILLARS,
    MAX_PROJECTILES,
    MAX_ZONES,
    PLINTH_HEIGHT,
    R_ARENA,
    PROJ_FLAG_FIRESTORM,
    REACTION_DUST_DEVIL,
    REACTION_FIRESTORM,
    REACTION_MAGMA_FRACTURE,
    REACTION_SHATTER,
    REACTION_SQUALL,
    REACTION_STEAM_VEIL,
    STATIC_PILLAR_COUNT,
    ZONE_DUST_DEVIL,
    ZONE_FIRE_TRAIL,
    ZONE_INFERNO_TELEGRAPH,
    ZONE_MIST,
    ZONE_MOLTEN,
    ZONE_STEAM,
    ZONE_VORTEX,
)
from kinetix.sim.physics import safe_norm, safe_normalize
from kinetix.sim.types import (
    FighterState,
    PillarState,
    ProjectileState,
    TickEvents,
    ZoneState,
    append_event,
)


def spawn_projectile(
    projectiles: ProjectileState,
    cond: jnp.ndarray,
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    radius: jnp.ndarray,
    owner_id: jnp.ndarray,
    team: jnp.ndarray,
    element_id: jnp.ndarray,
    ability_id: jnp.ndarray,
    damage: jnp.ndarray,
    knockback: jnp.ndarray,
    ttl: jnp.ndarray,
    flags: jnp.ndarray,
) -> ProjectileState:
    """Branchlessly insert a projectile into the first inactive slot (or evict lowest-ttl slot)."""
    free = ~projectiles.active
    has_free = jnp.any(free)
    evict_slot = jnp.argmin(projectiles.ttl)
    slot = jnp.where(has_free, jnp.argmax(free), evict_slot)
    mask = (jnp.arange(MAX_PROJECTILES) == slot) & cond
    return ProjectileState(
        active=jnp.where(mask, True, projectiles.active),
        pos=jnp.where(mask[:, None], pos.astype(jnp.float32), projectiles.pos),
        vel=jnp.where(mask[:, None], vel.astype(jnp.float32), projectiles.vel),
        radius=jnp.where(mask, jnp.float32(radius), projectiles.radius),
        owner_id=jnp.where(mask, jnp.int8(owner_id), projectiles.owner_id),
        team=jnp.where(mask, jnp.int8(team), projectiles.team),
        element_id=jnp.where(mask, jnp.uint8(element_id), projectiles.element_id),
        ability_id=jnp.where(mask, jnp.uint8(ability_id), projectiles.ability_id),
        damage=jnp.where(mask, jnp.float32(damage), projectiles.damage),
        knockback=jnp.where(mask, jnp.float32(knockback), projectiles.knockback),
        ttl=jnp.where(mask, jnp.int16(ttl), projectiles.ttl),
        hit_bitmask=jnp.where(mask, jnp.uint8(0), projectiles.hit_bitmask),
        flags=jnp.where(mask, jnp.uint8(flags), projectiles.flags),
    )


def spawn_zone(
    zones: ZoneState,
    cond: jnp.ndarray,
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    radius: jnp.ndarray,
    height: jnp.ndarray,
    kind: jnp.ndarray,
    element_id: jnp.ndarray,
    owner_id: jnp.ndarray,
    owner_team: jnp.ndarray,
    ttl: jnp.ndarray,
    power: jnp.ndarray,
) -> ZoneState:
    """Branchlessly insert a zone into the first inactive slot (or evict lowest-ttl slot)."""
    free = ~zones.active
    has_free = jnp.any(free)
    evict_slot = jnp.argmin(zones.ttl)
    slot = jnp.where(has_free, jnp.argmax(free), evict_slot)
    mask = (jnp.arange(MAX_ZONES) == slot) & cond
    return ZoneState(
        active=jnp.where(mask, True, zones.active),
        pos=jnp.where(mask[:, None], pos.astype(jnp.float32), zones.pos),
        vel=jnp.where(mask[:, None], vel.astype(jnp.float32), zones.vel),
        radius=jnp.where(mask, jnp.float32(radius), zones.radius),
        height=jnp.where(mask, jnp.float32(height), zones.height),
        kind=jnp.where(mask, jnp.uint8(kind), zones.kind),
        element_id=jnp.where(mask, jnp.uint8(element_id), zones.element_id),
        owner_id=jnp.where(mask, jnp.int8(owner_id), zones.owner_id),
        owner_team=jnp.where(mask, jnp.int8(owner_team), zones.owner_team),
        ttl=jnp.where(mask, jnp.int16(ttl), zones.ttl),
        max_ttl=jnp.where(mask, jnp.int16(ttl), zones.max_ttl),
        power=jnp.where(mask, jnp.float32(power), zones.power),
        triggered=jnp.where(mask, False, zones.triggered),
    )


def spawn_dynamic_pillar(
    pillars: PillarState,
    cond: jnp.ndarray,
    xy: jnp.ndarray,
    owner_id: jnp.ndarray,
    owner_team: jnp.ndarray,
    plinth_height=PLINTH_HEIGHT,
    arena_radius=R_ARENA,
) -> PillarState:
    """Branchlessly spawn a 1.0m-tall dynamic Earthen Pillar into slots 4..15."""
    clamped_xy = clamp_to_octagon(xy, margin=DYN_PILLAR_RADIUS + 0.1, arena_radius=arena_radius)
    z_base = ground_height_at(clamped_xy, plinth_height)
    pos3 = jnp.array([clamped_xy[0], clamped_xy[1], z_base], dtype=jnp.float32)

    dyn_mask = jnp.arange(MAX_PILLARS) >= STATIC_PILLAR_COUNT
    free_dyn = (~pillars.active) & dyn_mask
    has_free = jnp.any(free_dyn)
    # If full, evict oldest dynamic pillar (smallest ttl among slots 4..15)
    dyn_ttls = jnp.where(dyn_mask, pillars.ttl, jnp.int16(32767))
    slot = jnp.where(has_free, jnp.argmax(free_dyn), jnp.argmin(dyn_ttls))
    mask = (jnp.arange(MAX_PILLARS) == slot) & cond
    return PillarState(
        active=jnp.where(mask, True, pillars.active),
        is_static=pillars.is_static,
        pos=jnp.where(mask[:, None], pos3, pillars.pos),
        radius=jnp.where(mask, jnp.float32(DYN_PILLAR_RADIUS), pillars.radius),
        height=jnp.where(mask, jnp.float32(DYN_PILLAR_HEIGHT), pillars.height),
        hp=jnp.where(mask, jnp.float32(DYN_PILLAR_HP), pillars.hp),
        max_hp=jnp.where(mask, jnp.float32(DYN_PILLAR_HP), pillars.max_hp),
        owner_id=jnp.where(mask, jnp.int8(owner_id), pillars.owner_id),
        owner_team=jnp.where(mask, jnp.int8(owner_team), pillars.owner_team),
        ttl=jnp.where(mask, jnp.int16(DYN_PILLAR_TTL), pillars.ttl),
    )


def trigger_hit_reactions(
    fighters: FighterState,
    projectiles: ProjectileState,
    zones: ZoneState,
    events: TickEvents,
    hit_cond: jnp.ndarray,
    src_id: jnp.ndarray,
    dst_id: jnp.ndarray,
    hit_elem_id: jnp.ndarray,
    ability_id: jnp.ndarray,
    power_scale: jnp.ndarray,
    reactions_count: jnp.ndarray,
    record_events: bool = True,
) -> tuple[FighterState, ProjectileState, ZoneState, TickEvents, jnp.ndarray, jnp.ndarray]:
    """Evaluate fighter-hit cross-element reactions (STEAM_VEIL, MAGMA_FRACTURE, SHATTER, SQUALL).

    Returns updated (fighters, projectiles, zones, events, bonus_dmg, reactions_count).
    """
    _append_event = functools.partial(append_event, record_events=record_events)
    dst_wet = fighters.wet_ticks[dst_id] > 0
    dst_chilled = fighters.chilled_ticks[dst_id] > 0
    dst_ignited = fighters.ignited_ticks[dst_id] > 0
    dst_pos = fighters.pos[dst_id]
    src_team = fighters.team[src_id]

    # 1. STEAM_VEIL (Fire + Water)
    is_steam = hit_cond & (
        ((hit_elem_id == ELEM_FIRE) & dst_wet) | ((hit_elem_id == ELEM_WATER) & dst_ignited)
    )
    steam_bonus = jnp.where(is_steam, 14.0 * power_scale, 0.0)
    fighters = fighters._replace(
        wet_ticks=fighters.wet_ticks.at[dst_id].set(
            jnp.where(is_steam, jnp.int16(0), fighters.wet_ticks[dst_id])
        ),
        ignited_ticks=fighters.ignited_ticks.at[dst_id].set(
            jnp.where(is_steam, jnp.int16(0), fighters.ignited_ticks[dst_id])
        ),
    )
    zones = spawn_zone(
        zones,
        cond=is_steam,
        pos=dst_pos,
        vel=jnp.zeros((2,), dtype=jnp.float32),
        radius=jnp.float32(2.8),
        height=jnp.float32(2.4),
        kind=jnp.uint8(ZONE_STEAM),
        element_id=jnp.uint8(ELEM_WATER),
        owner_id=src_id,
        owner_team=src_team,
        ttl=jnp.int16(30),  # 1.5s
        power=power_scale,
    )
    events = _append_event(
        events,
        is_steam,
        EVENT_REACTION,
        src_id,
        dst_id,
        ability_id,
        REACTION_STEAM_VEIL,
        steam_bonus,
        dst_pos,
    )

    # 2. MAGMA_FRACTURE on Ignited fighter (Earth hitting Ignited -> strips armor + MOLTEN zone)
    is_magma_hit = hit_cond & (hit_elem_id == ELEM_EARTH) & dst_ignited
    magma_bonus = jnp.where(is_magma_hit, 10.0 * power_scale, 0.0)
    fighters = fighters._replace(
        armored_ticks=fighters.armored_ticks.at[dst_id].set(
            jnp.where(is_magma_hit, jnp.int16(0), fighters.armored_ticks[dst_id])
        ),
        armor_reduction=fighters.armor_reduction.at[dst_id].set(
            jnp.where(is_magma_hit, jnp.float32(0.0), fighters.armor_reduction[dst_id])
        ),
        ignited_ticks=fighters.ignited_ticks.at[dst_id].set(
            jnp.where(is_magma_hit, jnp.int16(0), fighters.ignited_ticks[dst_id])
        ),
    )
    zones = spawn_zone(
        zones,
        cond=is_magma_hit,
        pos=dst_pos,
        vel=jnp.zeros((2,), dtype=jnp.float32),
        radius=jnp.float32(2.4),
        height=jnp.float32(0.8),
        kind=jnp.uint8(ZONE_MOLTEN),
        element_id=jnp.uint8(ELEM_FIRE),
        owner_id=src_id,
        owner_team=src_team,
        ttl=jnp.int16(60),  # 3.0s
        power=power_scale,
    )
    events = _append_event(
        events,
        is_magma_hit,
        EVENT_REACTION,
        src_id,
        dst_id,
        ability_id,
        REACTION_MAGMA_FRACTURE,
        magma_bonus,
        dst_pos,
    )

    # 4. SHATTER (Water + Earth): Earth hit on Wet/Chilled -> 0.8s (16 ticks) stun + fracture burst
    is_shatter = hit_cond & (hit_elem_id == ELEM_EARTH) & (dst_wet | dst_chilled)
    shatter_bonus = jnp.where(is_shatter, 16.0 * power_scale, 0.0)
    fighters = fighters._replace(
        stunned_ticks=fighters.stunned_ticks.at[dst_id].set(
            jnp.where(
                is_shatter,
                jnp.maximum(fighters.stunned_ticks[dst_id], jnp.int16(16)),
                fighters.stunned_ticks[dst_id],
            )
        ),
        wet_ticks=fighters.wet_ticks.at[dst_id].set(
            jnp.where(is_shatter, jnp.int16(0), fighters.wet_ticks[dst_id])
        ),
        chilled_ticks=fighters.chilled_ticks.at[dst_id].set(
            jnp.where(is_shatter, jnp.int16(0), fighters.chilled_ticks[dst_id])
        ),
    )
    events = _append_event(
        events,
        is_shatter,
        EVENT_REACTION,
        src_id,
        dst_id,
        ability_id,
        REACTION_SHATTER,
        shatter_bonus,
        dst_pos,
    )

    # 5. SQUALL (Water + Air): Air hit on Wet fighter -> spreads Wet + 45% slow in 3.5m ring & slows enemy projectiles
    is_squall = hit_cond & (hit_elem_id == ELEM_AIR) & dst_wet
    squall_bonus = jnp.where(is_squall, 8.0 * power_scale, 0.0)
    # Spread Wet + Chilled to enemies within 3.5m of dst_pos
    dists_f = safe_norm(fighters.pos[:, :2] - dst_pos[None, :2], axis=-1)
    in_squall_f = is_squall & fighters.active & fighters.alive & (fighters.team != src_team) & (dists_f <= 3.5)
    fighters = fighters._replace(
        wet_ticks=jnp.where(in_squall_f, jnp.maximum(fighters.wet_ticks, jnp.int16(40)), fighters.wet_ticks),
        chilled_ticks=jnp.where(
            in_squall_f, jnp.maximum(fighters.chilled_ticks, jnp.int16(40)), fighters.chilled_ticks
        ),
    )
    # Slow enemy projectiles within 3.5m by 45%
    dists_p = safe_norm(projectiles.pos[:, :2] - dst_pos[None, :2], axis=-1)
    in_squall_p = is_squall & projectiles.active & (projectiles.team != src_team) & (dists_p <= 3.5)
    projectiles = projectiles._replace(
        vel=jnp.where(in_squall_p[:, None], projectiles.vel * 0.55, projectiles.vel)
    )
    events = _append_event(
        events,
        is_squall,
        EVENT_REACTION,
        src_id,
        dst_id,
        ability_id,
        REACTION_SQUALL,
        squall_bonus,
        dst_pos,
    )

    any_rx = (
        is_steam.astype(jnp.int32)
        + is_magma_hit.astype(jnp.int32)
        + is_shatter.astype(jnp.int32)
        + is_squall.astype(jnp.int32)
    )
    reactions_count = reactions_count.at[src_id].add(any_rx)
    total_bonus = steam_bonus + magma_bonus + shatter_bonus + squall_bonus
    return fighters, projectiles, zones, events, total_bonus, reactions_count


def trigger_pillar_magma_fracture(
    pillars: PillarState,
    zones: ZoneState,
    events: TickEvents,
    pillar_idx: jnp.ndarray,
    cond: jnp.ndarray,
    src_id: jnp.ndarray,
    src_team: jnp.ndarray,
    ability_id: jnp.ndarray,
    power_scale: jnp.ndarray,
    reactions_count: jnp.ndarray,
    record_events: bool = True,
) -> tuple[PillarState, ZoneState, TickEvents, jnp.ndarray]:
    """Melt a dynamic Earthen Pillar into a 3.0s MOLTEN lava zone (MAGMA_FRACTURE)."""
    _append_event = functools.partial(append_event, record_events=record_events)
    is_dyn = pillars.active[pillar_idx] & (~pillars.is_static[pillar_idx])
    do_melt = cond & is_dyn
    p_pos = pillars.pos[pillar_idx]
    pillars = pillars._replace(
        active=pillars.active.at[pillar_idx].set(jnp.where(do_melt, False, pillars.active[pillar_idx])),
        hp=pillars.hp.at[pillar_idx].set(jnp.where(do_melt, jnp.float32(0.0), pillars.hp[pillar_idx])),
    )
    zones = spawn_zone(
        zones,
        cond=do_melt,
        pos=p_pos,
        vel=jnp.zeros((2,), dtype=jnp.float32),
        radius=jnp.float32(2.4),
        height=jnp.float32(0.8),
        kind=jnp.uint8(ZONE_MOLTEN),
        element_id=jnp.uint8(ELEM_FIRE),
        owner_id=src_id,
        owner_team=src_team,
        ttl=jnp.int16(60),
        power=power_scale,
    )
    events = _append_event(
        events, do_melt, EVENT_PILLAR_BREAK, src_id, -1, ability_id, 0, 0.0, p_pos
    )
    events = _append_event(
        events,
        do_melt,
        EVENT_REACTION,
        src_id,
        -1,
        ability_id,
        REACTION_MAGMA_FRACTURE,
        15.0 * power_scale,
        p_pos,
    )
    reactions_count = reactions_count.at[src_id].add(do_melt.astype(jnp.int32))
    return pillars, zones, events, reactions_count


def process_world_element_reactions(
    fighters: FighterState,
    projectiles: ProjectileState,
    zones: ZoneState,
    pillars: PillarState,
    events: TickEvents,
    reactions_count: jnp.ndarray,
    record_events: bool = True,
) -> tuple[FighterState, ProjectileState, ZoneState, TickEvents, jnp.ndarray]:
    """Process continuous zone/projectile/pillar world reactions each tick:
      - FIRESTORM (3): Air Vortex intersecting Fire projectile -> +50% radius, +25% speed, +35% dmg
      - SQUALL (5): Air Vortex intersecting MIST zone -> spreads Wet + 45% slow
      - DUST_DEVIL (6): Air Vortex overlapping dynamic Pillar or MOLTEN zone -> moving DUST_DEVIL
    """
    _append_event = functools.partial(append_event, record_events=record_events)
    # 1. FIRESTORM: active ZONE_VORTEX vs active unboosted Fire projectiles
    is_vortex = zones.active & (zones.kind == ZONE_VORTEX)  # (16,)
    is_fire_proj = (
        projectiles.active
        & (projectiles.element_id == ELEM_FIRE)
        & ((projectiles.flags & PROJ_FLAG_FIRESTORM) == 0)
    )  # (32,)
    diff_pv = projectiles.pos[:, None, :2] - zones.pos[None, :, :2]  # (32, 16, 2)
    dist_pv = safe_norm(diff_pv, axis=-1)  # (32, 16)
    overlap_pv = is_fire_proj[:, None] & is_vortex[None, :] & (dist_pv <= (zones.radius[None, :] + projectiles.radius[:, None]))
    proj_boosted = jnp.any(overlap_pv, axis=1)  # (32,)
    first_vortex = jnp.argmax(overlap_pv, axis=1)  # (32,)

    projectiles = projectiles._replace(
        radius=jnp.where(proj_boosted, projectiles.radius * 1.5, projectiles.radius),
        vel=jnp.where(proj_boosted[:, None], projectiles.vel * 1.25, projectiles.vel),
        damage=jnp.where(proj_boosted, projectiles.damage * 1.35, projectiles.damage),
        flags=jnp.where(
            proj_boosted,
            (projectiles.flags | jnp.uint8(PROJ_FLAG_FIRESTORM)).astype(jnp.uint8),
            projectiles.flags,
        ),
    )
    any_firestorm = jnp.any(proj_boosted)
    fs_idx = jnp.argmax(proj_boosted)
    fs_v_idx = first_vortex[fs_idx]
    fs_src = zones.owner_id[fs_v_idx]
    fs_pos = projectiles.pos[fs_idx]
    events = _append_event(
        events,
        any_firestorm,
        EVENT_REACTION,
        fs_src,
        -1,
        projectiles.ability_id[fs_idx],
        REACTION_FIRESTORM,
        projectiles.damage[fs_idx],
        fs_pos,
    )
    reactions_count = reactions_count.at[jnp.clip(fs_src, 0, 3)].add(
        (any_firestorm & (fs_src >= 0)).astype(jnp.int32)
    )

    # 2. DUST_DEVIL: un-triggered ZONE_VORTEX overlapping any dynamic Pillar or MOLTEN zone
    vortex_ready = is_vortex & (~zones.triggered)  # (16,)
    is_dyn_pillar = pillars.active & (~pillars.is_static)  # (16,)
    diff_vp = zones.pos[:, None, :2] - pillars.pos[None, :, :2]  # (16, 16, 2)
    dist_vp = safe_norm(diff_vp, axis=-1)
    hit_pillar = jnp.any(
        vortex_ready[:, None] & is_dyn_pillar[None, :] & (dist_vp <= (zones.radius[:, None] + pillars.radius[None, :] + 0.5)),
        axis=1,
    )
    is_molten = zones.active & (zones.kind == ZONE_MOLTEN)
    diff_vm = zones.pos[:, None, :2] - zones.pos[None, :, :2]
    dist_vm = safe_norm(diff_vm, axis=-1)
    hit_molten = jnp.any(
        vortex_ready[:, None] & is_molten[None, :] & (dist_vm <= (zones.radius[:, None] + zones.radius[None, :])),
        axis=1,
    )
    spawn_dd_mask = vortex_ready & (hit_pillar | hit_molten)
    any_dd = jnp.any(spawn_dd_mask)
    dd_v_idx = jnp.argmax(spawn_dd_mask)
    dd_pos = zones.pos[dd_v_idx]
    dd_src = zones.owner_id[dd_v_idx]
    dd_team = zones.owner_team[dd_v_idx]
    dd_power = zones.power[dd_v_idx]

    # Direct Dust Devil toward nearest alive enemy
    enemy_mask = fighters.active & fighters.alive & (fighters.team != dd_team)
    enemy_dists = jnp.where(enemy_mask, safe_norm(fighters.pos[:, :2] - dd_pos[None, :2], axis=-1), 1e6)
    nearest_enemy = jnp.argmin(enemy_dists)
    dd_dir = safe_normalize(fighters.pos[nearest_enemy, :2] - dd_pos[:2])
    dd_vel = dd_dir * 3.8

    zones = zones._replace(
        triggered=jnp.where(jnp.arange(MAX_ZONES) == dd_v_idx, zones.triggered | any_dd, zones.triggered)
    )
    zones = spawn_zone(
        zones,
        cond=any_dd,
        pos=dd_pos,
        vel=dd_vel,
        radius=jnp.float32(2.0),
        height=jnp.float32(2.4),
        kind=jnp.uint8(ZONE_DUST_DEVIL),
        element_id=jnp.uint8(ELEM_AIR),
        owner_id=dd_src,
        owner_team=dd_team,
        ttl=jnp.int16(60),  # 3.0s
        power=dd_power,
    )
    events = _append_event(
        events,
        any_dd,
        EVENT_REACTION,
        dd_src,
        -1,
        0,
        REACTION_DUST_DEVIL,
        10.0 * dd_power,
        dd_pos,
    )
    reactions_count = reactions_count.at[jnp.clip(dd_src, 0, 3)].add(
        (any_dd & (dd_src >= 0)).astype(jnp.int32)
    )

    # 3. SQUALL from ZONE_VORTEX overlapping ZONE_MIST (spreads Wet + 45% slow + slows enemy projectiles)
    is_mist = zones.active & (zones.kind == ZONE_MIST)
    hit_mist = jnp.any(
        vortex_ready[:, None] & is_mist[None, :] & (dist_vm <= (zones.radius[:, None] + zones.radius[None, :])),
        axis=1,
    )
    any_sq = jnp.any(hit_mist)
    sq_v_idx = jnp.argmax(hit_mist)
    sq_pos = zones.pos[sq_v_idx]
    sq_src = zones.owner_id[sq_v_idx]
    sq_team = zones.owner_team[sq_v_idx]
    zones = zones._replace(
        triggered=jnp.where(jnp.arange(MAX_ZONES) == sq_v_idx, zones.triggered | any_sq, zones.triggered)
    )
    dists_f = safe_norm(fighters.pos[:, :2] - sq_pos[None, :2], axis=-1)
    in_sq_f = any_sq & fighters.active & fighters.alive & (fighters.team != sq_team) & (dists_f <= 3.5)
    fighters = fighters._replace(
        wet_ticks=jnp.where(in_sq_f, jnp.maximum(fighters.wet_ticks, jnp.int16(40)), fighters.wet_ticks),
        chilled_ticks=jnp.where(
            in_sq_f, jnp.maximum(fighters.chilled_ticks, jnp.int16(40)), fighters.chilled_ticks
        ),
    )
    dists_p = safe_norm(projectiles.pos[:, :2] - sq_pos[None, :2], axis=-1)
    in_sq_p = any_sq & projectiles.active & (projectiles.team != sq_team) & (dists_p <= 3.5)
    projectiles = projectiles._replace(
        vel=jnp.where(in_sq_p[:, None], projectiles.vel * 0.55, projectiles.vel)
    )
    events = _append_event(
        events,
        any_sq,
        EVENT_REACTION,
        sq_src,
        -1,
        0,
        REACTION_SQUALL,
        8.0,
        sq_pos,
    )
    reactions_count = reactions_count.at[jnp.clip(sq_src, 0, 3)].add(
        (any_sq & (sq_src >= 0)).astype(jnp.int32)
    )

    return fighters, projectiles, zones, events, reactions_count
