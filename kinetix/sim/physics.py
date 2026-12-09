"""Vectorized pure-JAX physics: swept-segment vs. circle, 3D LoS raycast, pillar/fighter collisions."""

from __future__ import annotations

import jax.numpy as jnp

from kinetix.sim.arena import clamp_to_octagon, ground_height_at
from kinetix.sim.config import (
    EPS,
    FIGHTER_EYE_OFFSET,
    FIGHTER_HEIGHT,
    FIGHTER_RADIUS,
    PLINTH_HEIGHT,
    R_ARENA,
    ZONE_MIST,
    ZONE_STEAM,
)
from kinetix.sim.types import FighterState, PillarState, ZoneState


def safe_norm(v: jnp.ndarray, axis: int = -1, keepdims: bool = False) -> jnp.ndarray:
    """NaN-safe Euclidean norm using sqrt(sum(v^2) + EPS)."""
    return jnp.sqrt(jnp.sum(v * v, axis=axis, keepdims=keepdims) + EPS)


def safe_normalize(v: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    """NaN-safe unit vector; zero vector maps to ~0 instead of NaN."""
    return v / safe_norm(v, axis=axis, keepdims=True)


def swept_segment_circle_hit(
    p0: jnp.ndarray,
    p1: jnp.ndarray,
    center: jnp.ndarray,
    combined_radius: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact 2D swept line-segment [p0, p1] vs. circle(center, combined_radius) intersection.

    Supports arbitrary broadcastable batch shapes where last dim is 2.
    Returns:
      hit: bool[...] True iff segment intersects or starts inside circle
      t_hit: float32[...] earliest normalized entry parameter in [0, 1] (1.0 if no hit)
    """
    d = p1 - p0  # (..., 2)
    f = p0 - center  # (..., 2)
    a = jnp.sum(d * d, axis=-1)  # (...)
    b = 2.0 * jnp.sum(f * d, axis=-1)
    r2 = combined_radius * combined_radius
    c = jnp.sum(f * f, axis=-1) - r2

    # Case 1: already inside at p0 (c <= 0)
    inside_start = c <= 0.0

    # Case 2: moving segment (a > EPS)
    disc = b * b - 4.0 * a * c
    has_roots = (disc >= 0.0) & (a > EPS)
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0) + EPS)
    denom = 2.0 * jnp.where(a > EPS, a, 1.0)
    t1 = (-b - sqrt_disc) / denom
    t2 = (-b + sqrt_disc) / denom

    # Segment enters circle iff t1 in [0, 1] (inside_start already handles c <= 0)
    seg_hit = has_roots & (t1 >= 0.0) & (t1 <= 1.0)
    t_enter = jnp.where(inside_start, 0.0, jnp.clip(t1, 0.0, 1.0))

    hit = inside_start | seg_hit
    t_hit = jnp.where(hit, t_enter, 1.0)
    return hit, t_hit


def swept_segment_cylinder_3d(
    p0: jnp.ndarray,
    p1: jnp.ndarray,
    cyl_pos: jnp.ndarray,
    cyl_radius: jnp.ndarray,
    cyl_height: jnp.ndarray,
    obj_radius: jnp.ndarray,
    obj_height: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """2D swept-segment vs. circle + 3D vertical Z-interval overlap at impact parameter t_hit.

    p0, p1: (..., 3) start and end of moving object base/center.
    cyl_pos: (..., 3) cylinder base (x, y, z_base).
    obj_height: vertical span [z, z + obj_height] of moving object (for projectiles, 2*r centered or [z-r, z+r]).
    """
    hit_2d, t_hit = swept_segment_circle_hit(
        p0[..., :2], p1[..., :2], cyl_pos[..., :2], cyl_radius + obj_radius
    )
    z_at_hit = p0[..., 2] + t_hit * (p1[..., 2] - p0[..., 2])
    cyl_z_min = cyl_pos[..., 2]
    cyl_z_max = cyl_pos[..., 2] + cyl_height
    # Vertical interval overlap: [z_at_hit - obj_height*0.5, z_at_hit + obj_height*0.5] vs [cyl_z_min, cyl_z_max]
    half_h = 0.5 * obj_height
    z_overlap = ((z_at_hit + half_h) >= cyl_z_min) & ((z_at_hit - half_h) <= cyl_z_max)
    hit = hit_2d & z_overlap
    return hit, jnp.where(hit, t_hit, 1.0)


def compute_los_components(
    fighters: FighterState,
    pillars: PillarState,
    zones: ZoneState,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Vectorized 3D LoS raycast for all (4, 4) fighter pairs.

    Checks:
      1. Static monoliths & dynamic Earthen Pillars (slots 0..15): 2D ray-circle + ray Z at hit <= pillar_top.
         Note: Standing on +1.2m plinth gives z_eye = 2.5m, clearing 1.0m Earthen Pillars!
      2. Dense LoS-blocking zones: STEAM (kind=3, h=2.4m) and MIST (kind=2, h=2.4m).
    Returns bool[4, 4] masks for clear LoS, pillar blocking, and steam blocking.
    """
    # Use chest/sightline height (z + 0.85m) for pillar occlusion so 1.0m Earthen Pillars
    # block flat-ground LoS (0.85 <= 1.0) while +1.2m plinths see clearly over them (1.45 > 1.0).
    sight = fighters.pos.at[:, 2].add(0.85)  # (4, 3)
    eye = fighters.pos.at[:, 2].add(FIGHTER_EYE_OFFSET)  # (4, 3)
    # Pairwise rays from i to j: (4, 4, 3)
    p0_p = sight[:, None, None, :]  # (4, 4, 1, 3) -> broadcast over targets
    p1_p = sight[None, :, None, :]  # (1, 4, 1, 3)

    # 1. Check against all 16 pillars: broadcast to (4, 4, 16)
    cyl_xy = pillars.pos[None, None, :, :2]  # (1, 1, 16, 2)
    cyl_r = pillars.radius[None, None, :]  # (1, 1, 16)
    hit_2d, t_hit = swept_segment_circle_hit(p0_p[..., :2], p1_p[..., :2], cyl_xy, cyl_r)
    ray_z = p0_p[..., 2] + t_hit * (p1_p[..., 2] - p0_p[..., 2])  # (4, 4, 16)
    pillar_top = pillars.pos[None, None, :, 2] + pillars.height[None, None, :]
    pillar_base = pillars.pos[None, None, :, 2]
    blocked_by_pillar = (
        pillars.active[None, None, :]
        & hit_2d
        & (ray_z <= pillar_top)
        & (ray_z >= pillar_base - 0.1)
    )
    any_pillar_block = jnp.any(blocked_by_pillar, axis=-1)  # (4, 4)

    # 2. Check against LoS-blocking zones (STEAM=3, MIST=2) at eye height: broadcast to (4, 4, 16)
    e0_p = eye[:, None, None, :]
    e1_p = eye[None, :, None, :]
    is_los_zone = zones.active & ((zones.kind == ZONE_STEAM) | (zones.kind == ZONE_MIST))
    z_xy = zones.pos[None, None, :, :2]
    z_r = zones.radius[None, None, :]
    zhit_2d, zt_hit = swept_segment_circle_hit(e0_p[..., :2], e1_p[..., :2], z_xy, z_r)
    zray_z = e0_p[..., 2] + zt_hit * (e1_p[..., 2] - e0_p[..., 2])
    zone_top = zones.pos[None, None, :, 2] + zones.height[None, None, :]
    blocked_by_zone = is_los_zone[None, None, :] & zhit_2d & (zray_z <= zone_top)
    any_zone_block = jnp.any(blocked_by_zone, axis=-1)  # (4, 4)
    any_steam_block = jnp.any(blocked_by_zone & (zones.kind == ZONE_STEAM)[None, None, :], axis=-1)

    # Self-LoS is always True for active alive fighters; inactive/dead targets are False
    same_fighter = jnp.eye(4, dtype=jnp.bool_)
    both_valid = (fighters.active & fighters.alive)[:, None] & (
        fighters.active & fighters.alive
    )[None, :]
    has_los = both_valid & (same_fighter | (~any_pillar_block & ~any_zone_block))
    return has_los, both_valid & any_pillar_block, both_valid & any_steam_block


def compute_los_matrix(
    fighters: FighterState,
    pillars: PillarState,
    zones: ZoneState,
) -> jnp.ndarray:
    """Return unobstructed LoS for all fighter pairs."""
    has_los, _, _ = compute_los_components(fighters, pillars, zones)
    return has_los


def resolve_fighter_pillar_collisions(
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    alive_mask: jnp.ndarray,
    pillars: PillarState,
    arena_radius=R_ARENA,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Push fighters out of solid pillars unless they are airborne above pillar top.

    Returns:
      new_pos: float32[4, 3]
      new_vel: float32[4, 3]
      wall_slammed: bool[4] True if fighter hit a pillar at high horizontal speed (>8 m/s)
    """
    # Compute pairwise overlaps: (4, 16)
    diff = pos[:, None, :2] - pillars.pos[None, :, :2]  # (4, 16, 2)
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + EPS)  # (4, 16)
    min_dist = FIGHTER_RADIUS + pillars.radius[None, :]  # (4, 16)
    pillar_top = pillars.pos[None, :, 2] + pillars.height[None, :]  # (4, 16)
    # Fighter clears pillar vertically if fighter base z >= pillar_top - 0.05
    z_blocked = pos[:, None, 2] < (pillar_top - 0.05)
    colliding = (
        alive_mask[:, None] & pillars.active[None, :] & z_blocked & (dist < min_dist)
    )

    # Normal pointing from pillar center to fighter
    normal = diff / dist[:, :, None]  # (4, 16, 2)
    penetration = jnp.where(colliding, min_dist - dist, 0.0)  # (4, 16)
    push = jnp.sum(normal * penetration[:, :, None], axis=1)  # (4, 2)
    new_xy = clamp_to_octagon(pos[:, :2] + push, margin=FIGHTER_RADIUS, arena_radius=arena_radius)
    new_pos = pos.at[:, :2].set(new_xy)

    # Detect high-speed wall slam (e.g. knocked into an Earthen Pillar or monolith)
    speed_xy = safe_norm(vel[:, :2], axis=-1)  # (4,)
    hit_any_pillar = jnp.any(colliding, axis=-1)  # (4,)
    # Check if velocity was pointing into the pillar
    vel_into = jnp.sum(vel[:, None, :2] * normal, axis=-1)  # (4, 16), negative = into wall
    slam_contact = jnp.any(colliding & (vel_into < -6.5), axis=-1)
    wall_slammed = hit_any_pillar & slam_contact & (speed_xy > 6.5)

    # Cancel inward velocity component on collision
    # Compute average collision normal for velocity cancellation
    coll_norm_sum = jnp.sum(jnp.where(colliding[:, :, None], normal, 0.0), axis=1)  # (4, 2)
    coll_norm = safe_normalize(coll_norm_sum, axis=-1)
    v_dot_n = jnp.sum(vel[:, :2] * coll_norm, axis=-1, keepdims=True)
    cancel_vel = jnp.where(
        hit_any_pillar[:, None] & (v_dot_n < 0.0),
        vel[:, :2] - v_dot_n * coll_norm,
        vel[:, :2],
    )
    new_vel = vel.at[:, :2].set(cancel_vel)
    return new_pos, new_vel, wall_slammed


def resolve_fighter_fighter_collisions(
    pos: jnp.ndarray,
    alive_mask: jnp.ndarray,
    arena_radius=R_ARENA,
) -> jnp.ndarray:
    """Soft-separate overlapping alive fighters on the same height layer."""
    diff = pos[:, None, :2] - pos[None, :, :2]  # (4, 4, 2)
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + EPS)  # (4, 4)
    z_diff = jnp.abs(pos[:, None, 2] - pos[None, :, 2])  # (4, 4)
    min_dist = 2.0 * FIGHTER_RADIUS
    not_self = ~jnp.eye(4, dtype=jnp.bool_)
    both_alive = alive_mask[:, None] & alive_mask[None, :]
    overlapping = not_self & both_alive & (z_diff < FIGHTER_HEIGHT * 0.8) & (dist < min_dist)

    normal = diff / dist[:, :, None]
    push_mag = jnp.where(overlapping, 0.5 * (min_dist - dist), 0.0)
    push = jnp.sum(normal * push_mag[:, :, None], axis=1)
    new_xy = clamp_to_octagon(pos[:, :2] + push, margin=FIGHTER_RADIUS, arena_radius=arena_radius)
    return pos.at[:, :2].set(new_xy)


def integrate_fighter_vertical(
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    dt: jnp.ndarray,
    gravity: jnp.ndarray,
    plinth_height: jnp.ndarray | float = PLINTH_HEIGHT,
    z_max: float = 5.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Integrate vertical motion with gravity and snap smoothly to plinth/floor ground height."""
    ground_z = ground_height_at(pos[:, :2], plinth_height)  # (4,)
    new_vz = vel[:, 2] - gravity * dt
    new_z = pos[:, 2] + new_vz * dt
    on_ground = new_z <= ground_z
    final_z = jnp.where(on_ground, ground_z, new_z)
    final_vz = jnp.where(on_ground, jnp.maximum(0.0, new_vz), new_vz)
    final_z = jnp.minimum(final_z, z_max)
    final_vz = jnp.where(new_z >= z_max, jnp.minimum(final_vz, 0.0), final_vz)
    return pos.at[:, 2].set(final_z), vel.at[:, 2].set(final_vz)
