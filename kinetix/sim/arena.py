"""Arena geometry ("Kinetic Sanctum", arena_id = 0): octagon clamp, plinths, static monoliths."""

from __future__ import annotations

import math

import jax.numpy as jnp

from kinetix.sim.config import (
    EPS,
    MAX_PILLARS,
    MONOLITH_COORDS,
    MONOLITH_HEIGHT,
    MONOLITH_RADIUS,
    PLINTH_COORDS,
    PLINTH_HEIGHT,
    PLINTH_RAMP_RADIUS,
    PLINTH_TOP_RADIUS,
    R_ARENA,
    SHRINE_POS,
    SHRINE_RADIUS,
    STATIC_PILLAR_COUNT,
)
from kinetix.sim.types import PillarState

# Regular octagon inscribed in radius R_ARENA (8 outward normals at 22.5 deg + k*45 deg)
_OCT_ANGLES = jnp.array([(k + 0.5) * (math.pi / 4.0) for k in range(8)], dtype=jnp.float32)
OCT_NORMALS = jnp.stack([jnp.cos(_OCT_ANGLES), jnp.sin(_OCT_ANGLES)], axis=-1)  # float32[8, 2]
OCT_APOTHEM: float = R_ARENA * math.cos(math.pi / 8.0)  # ~14.782m

PLINTH_XY = jnp.array(PLINTH_COORDS, dtype=jnp.float32)  # float32[2, 2]
MONOLITH_XY = jnp.array(MONOLITH_COORDS, dtype=jnp.float32)  # float32[4, 2]


def init_static_pillars(enable_monoliths=True) -> PillarState:
    """Create initial PillarState with the 4 static basalt monoliths in slots 0..3."""
    active = jnp.zeros((MAX_PILLARS,), dtype=jnp.bool_).at[:STATIC_PILLAR_COUNT].set(jnp.bool_(enable_monoliths))
    is_static = jnp.zeros((MAX_PILLARS,), dtype=jnp.bool_).at[:STATIC_PILLAR_COUNT].set(True)
    pos = jnp.zeros((MAX_PILLARS, 3), dtype=jnp.float32)
    pos = pos.at[:STATIC_PILLAR_COUNT, :2].set(MONOLITH_XY)
    radius = jnp.zeros((MAX_PILLARS,), dtype=jnp.float32).at[:STATIC_PILLAR_COUNT].set(
        MONOLITH_RADIUS
    )
    height = jnp.zeros((MAX_PILLARS,), dtype=jnp.float32).at[:STATIC_PILLAR_COUNT].set(
        MONOLITH_HEIGHT
    )
    hp = jnp.zeros((MAX_PILLARS,), dtype=jnp.float32).at[:STATIC_PILLAR_COUNT].set(1e6)
    max_hp = jnp.zeros((MAX_PILLARS,), dtype=jnp.float32).at[:STATIC_PILLAR_COUNT].set(1e6)
    owner_id = jnp.full((MAX_PILLARS,), -1, dtype=jnp.int8)
    owner_team = jnp.full((MAX_PILLARS,), -1, dtype=jnp.int8)
    ttl = jnp.zeros((MAX_PILLARS,), dtype=jnp.int16)
    return PillarState(
        active=active,
        is_static=is_static,
        pos=pos,
        radius=radius,
        height=height,
        hp=hp,
        max_hp=max_hp,
        owner_id=owner_id,
        owner_team=owner_team,
        ttl=ttl,
    )


def clamp_to_octagon(xy: jnp.ndarray, margin: float = 0.0, arena_radius=R_ARENA) -> jnp.ndarray:
    """Smoothly clamp 2D position(s) (..., 2) inside the regular octagon with optional margin."""
    limit = arena_radius * math.cos(math.pi / 8.0) - margin
    # Two-pass projection onto the 8 half-spaces guarantees exact octagon containment even at corners
    pos = xy
    for _ in range(2):
        # proj: (..., 8)
        proj = jnp.einsum("...d,kd->...k", pos, OCT_NORMALS)
        excess = jnp.maximum(0.0, proj - limit)  # (..., 8)
        # Subtract the largest violated normal push (or sum clipped)
        max_k = jnp.argmax(excess, axis=-1)  # (...)
        max_ex = jnp.take_along_axis(excess, max_k[..., None], axis=-1)  # (..., 1)
        normal = OCT_NORMALS[max_k]  # (..., 2)
        pos = pos - max_ex * normal
    return pos


def ground_height_at(xy: jnp.ndarray, plinth_height=PLINTH_HEIGHT) -> jnp.ndarray:
    """Compute continuous walkable ground elevation z_ground(x, y) for shape (..., 2).

    Returns 0.0 on the main floor, ramps linearly from 0.0 at ramp_r=4.2m to h=1.2m
    at top_r=2.6m, and stays flat at 1.2m inside top_r.
    """
    diff = xy[..., None, :] - PLINTH_XY  # (..., 2, 2)
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + EPS)  # (..., 2)
    ramp_span = PLINTH_RAMP_RADIUS - PLINTH_TOP_RADIUS
    t = jnp.clip((PLINTH_RAMP_RADIUS - dist) / ramp_span, 0.0, 1.0)
    heights = t * plinth_height
    return jnp.max(heights, axis=-1)


def is_outside_octagon(xy: jnp.ndarray, margin: float = 0.0, arena_radius=R_ARENA) -> jnp.ndarray:
    """Return True if 2D point(s) (..., 2) lie outside the octagon (minus margin)."""
    proj = jnp.einsum("...d,kd->...k", xy, OCT_NORMALS)
    return jnp.any(proj > (arena_radius * math.cos(math.pi / 8.0) - margin), axis=-1)


def arena_header_dict(config=None) -> dict:
    """Return canonical arena geometry dict for the .kxr JSON header (Spec Section 3.2)."""
    return {
        "radius": float(R_ARENA if config is None else config.arena_radius),
        "monoliths": [
            {"x": float(x), "y": float(y), "r": float(MONOLITH_RADIUS), "h": float(MONOLITH_HEIGHT)}
            for (x, y) in MONOLITH_COORDS
            if config is None or bool(config.enable_monoliths)
        ],
        "plinths": [
            {
                "x": float(x),
                "y": float(y),
                "top_r": float(PLINTH_TOP_RADIUS),
                "ramp_r": float(PLINTH_RAMP_RADIUS),
                "h": float(PLINTH_HEIGHT if config is None else config.plinth_height),
            }
            for (x, y) in PLINTH_COORDS
            if config is None or float(config.plinth_height) > 0.0
        ],
        "shrine": {
            "x": float(SHRINE_POS[0]),
            "y": float(SHRINE_POS[1]),
            "r": float(SHRINE_RADIUS),
        },
    }
