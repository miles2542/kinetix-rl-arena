"""Canonical constants, IDs, and EnvConfig PyTree for Kinetix RL Arena."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

# Simulation timing
TICK_HZ: int = 20
DT: float = 1.0 / TICK_HZ  # 0.05s
MAX_TICKS: int = 1800  # 90s hard cap

# Static entity capacities (identical across 1v1 and 2v2)
MAX_FIGHTERS: int = 4
MAX_PROJECTILES: int = 32
MAX_ZONES: int = 16
MAX_PILLARS: int = 16
STATIC_PILLAR_COUNT: int = 4
MAX_OBJECTIVES: int = 2
MAX_EVENTS_PER_TICK: int = 24

# Action space dimensions
NUM_MOVE: int = 9
NUM_AIM: int = 33
POLAR_AIM_CENTER_BIN: int = 16
POLAR_AIM_OFFSETS_DEG: tuple[float, ...] = (
    -180.0, -145.0, -115.0, -90.0, -70.0, -55.0, -42.0, -32.0, -25.0,
    -20.0, -16.0, -13.0, -10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0,
    7.5, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 42.0, 55.0, 70.0,
    90.0, 115.0, 145.0, 180.0,
)
POLAR_AIM_OFFSETS_RAD: jnp.ndarray = jnp.deg2rad(jnp.array(POLAR_AIM_OFFSETS_DEG, dtype=jnp.float32))


def angle_to_polar_aim_bin(world_angle: jnp.ndarray, ref_angle: jnp.ndarray) -> jnp.ndarray:
    """Quantize a world bearing relative to the current target bearing."""
    delta = jnp.mod(world_angle - ref_angle + jnp.pi, 2.0 * jnp.pi) - jnp.pi
    return jnp.argmin(jnp.abs(delta[..., None] - POLAR_AIM_OFFSETS_RAD), axis=-1).astype(jnp.int32)


NUM_VERBS: int = 16
NUM_RANGE_TIERS: int = 4
RANGE_TIER_DISTANCES: tuple[float, float, float, float] = (0.0, 4.0, 7.5, 11.0)

# Element indices (bit positions in 4-bit element_mask)
ELEM_FIRE: int = 0
ELEM_WATER: int = 1
ELEM_EARTH: int = 2
ELEM_AIR: int = 3
ELEM_PRISMATIC: int = 4  # Visual/tag ID for 4-element Avatar / neutral combos
NUM_ELEMENTS: int = 4
ELEMENT_NAMES: tuple[str, str, str, str] = ("Fire", "Water", "Earth", "Air")

# Canonical verb IDs (0..15)
VERB_IDLE: int = 0
VERB_PRIMARY: int = 1
VERB_DASH: int = 2
VERB_GUARD_OR_CANCEL: int = 3
VERB_FIRE_1: int = 4  # Fireball
VERB_FIRE_2: int = 5  # Flame Sweep
VERB_FIRE_3: int = 6  # Inferno Drop (ground-targeted, feintable)
VERB_WATER_1: int = 7  # Frost Lance
VERB_WATER_2: int = 8  # Tidal Surge
VERB_WATER_3: int = 9  # Mist Prison (ground-targeted, feintable)
VERB_EARTH_1: int = 10  # Stone Shard
VERB_EARTH_2: int = 11  # Earthen Pillar (ground-targeted)
VERB_EARTH_3: int = 12  # Seismic Slam (self-centered, feintable)
VERB_AIR_1: int = 13  # Gale Crescent
VERB_AIR_2: int = 14  # Updraft Vortex (ground-targeted)
VERB_AIR_3: int = 15  # Tempest Gust (feintable)

# Which verbs use range_tier (ground-targeted)
GROUND_TARGETED_VERBS: tuple[int, ...] = (
    VERB_FIRE_3,
    VERB_WATER_3,
    VERB_EARTH_2,
    VERB_AIR_2,
)

# Cross-element reaction IDs (uint8)
REACTION_NONE: int = 0
REACTION_STEAM_VEIL: int = 1  # Fire + Water
REACTION_MAGMA_FRACTURE: int = 2  # Fire + Earth
REACTION_FIRESTORM: int = 3  # Fire + Air
REACTION_SHATTER: int = 4  # Water + Earth
REACTION_SQUALL: int = 5  # Water + Air
REACTION_DUST_DEVIL: int = 6  # Earth + Air

# Zone kind IDs (uint8)
ZONE_NONE: int = 0
ZONE_FIRE_TRAIL: int = 1
ZONE_MIST: int = 2
ZONE_STEAM: int = 3
ZONE_MOLTEN: int = 4
ZONE_VORTEX: int = 5
ZONE_DUST_DEVIL: int = 6
ZONE_INFERNO_TELEGRAPH: int = 7
ZONE_WATER_WAKE: int = 8

# Event type IDs (internal uint8 <-> .kxr JSON string)
EVENT_NONE: int = 0
EVENT_CAST_START: int = 1
EVENT_CAST_RELEASE: int = 2
EVENT_FEINT_CANCEL: int = 3
EVENT_DASH: int = 4
EVENT_GUARD_BLOCK: int = 5
EVENT_HIT: int = 6
EVENT_REACTION: int = 7
EVENT_PILLAR_SPAWN: int = 8
EVENT_PILLAR_BREAK: int = 9
EVENT_SHRINE_CAPTURE: int = 10
EVENT_KO: int = 11

EVENT_TYPE_NAMES: dict[int, str] = {
    EVENT_CAST_START: "cast_start",
    EVENT_CAST_RELEASE: "cast_release",
    EVENT_FEINT_CANCEL: "feint_cancel",
    EVENT_DASH: "dash",
    EVENT_GUARD_BLOCK: "guard_block",
    EVENT_HIT: "hit",
    EVENT_REACTION: "reaction",
    EVENT_PILLAR_SPAWN: "pillar_spawn",
    EVENT_PILLAR_BREAK: "pillar_break",
    EVENT_SHRINE_CAPTURE: "shrine_capture",
    EVENT_KO: "ko",
}

# Win reason IDs
WIN_REASON_ONGOING: int = 0
WIN_REASON_KO: int = 1
WIN_REASON_TIMEOUT_HP: int = 2
WIN_REASON_DRAW: int = 3

WIN_REASON_NAMES: dict[int, str] = {
    WIN_REASON_ONGOING: "ongoing",
    WIN_REASON_KO: "ko",
    WIN_REASON_TIMEOUT_HP: "timeout_hp",
    WIN_REASON_DRAW: "draw",
}

# Balance mode IDs
BALANCE_COMPETITIVE: int = 0
BALANCE_UNBOUND_AVATAR: int = 1

BALANCE_MODE_NAMES: dict[int, str] = {
    BALANCE_COMPETITIVE: "competitive",
    BALANCE_UNBOUND_AVATAR: "unbound_avatar",
}

# Projectile flags bitmask
PROJ_FLAG_PIERCING: int = 1 << 0
PROJ_FLAG_GUARD_CRACKER: int = 1 << 1
PROJ_FLAG_FIRESTORM: int = 1 << 2
PROJ_FLAG_REFLECTED: int = 1 << 3
PROJ_FLAG_APPLY_WET: int = 1 << 4
PROJ_FLAG_APPLY_IGNITE: int = 1 << 5
PROJ_FLAG_APPLY_CHILL: int = 1 << 6
PROJ_FLAG_ENERGY_ON_HIT: int = 1 << 7

# Fighter geometry & baseline physics
FIGHTER_RADIUS: float = 0.55
FIGHTER_HEIGHT: float = 1.6
FIGHTER_EYE_OFFSET: float = 1.3
BASE_MOVE_SPEED: float = 5.5
MAX_ENERGY: float = 100.0
GRAVITY: float = 12.0  # Calibrated so Air Dash vz=5.5 m/s peaks at 1.26m (>1.0m pillar)

# Arena ("Kinetic Sanctum", arena_id = 0)
ARENA_ID_DEFAULT: int = 0
R_ARENA: float = 16.0
MONOLITH_COORDS: tuple[tuple[float, float], ...] = (
    (7.5, 5.5),
    (-7.5, 5.5),
    (7.5, -5.5),
    (-7.5, -5.5),
)
MONOLITH_RADIUS: float = 1.4
MONOLITH_HEIGHT: float = 3.2

PLINTH_COORDS: tuple[tuple[float, float], ...] = (
    (0.0, 8.5),
    (0.0, -8.5),
)
PLINTH_TOP_RADIUS: float = 2.6
PLINTH_RAMP_RADIUS: float = 4.2
PLINTH_HEIGHT: float = 1.2

SHRINE_POS: tuple[float, float] = (0.0, 0.0)
SHRINE_RADIUS: float = 2.4

DYN_PILLAR_RADIUS: float = 0.9
DYN_PILLAR_HEIGHT: float = 1.0
DYN_PILLAR_HP: float = 45.0
DYN_PILLAR_TTL: int = 160  # 8.0s

# Numerical stability epsilon
EPS: float = 1e-8


def loadout_name(element_mask_int: int) -> str:
    """Return canonical human-readable loadout name for bitmask 1..15."""
    mask = int(element_mask_int) & 0x0F
    if mask == 0x0F:
        return "Avatar"
    parts = [ELEMENT_NAMES[i] for i in range(4) if (mask >> i) & 1]
    return "+".join(parts) if parts else "None"


def mask_int_to_bool4(element_mask_int: int) -> jnp.ndarray:
    """Convert uint8 bitmask (1..15) to JAX bool[4]."""
    return jnp.array([(element_mask_int >> i) & 1 for i in range(4)], dtype=jnp.bool_)


def bool4_to_mask_int(mask: jnp.ndarray) -> jnp.ndarray:
    """Convert JAX bool[..., 4] to uint8 bitmask."""
    weights = jnp.array([1, 2, 4, 8], dtype=jnp.uint8)
    return jnp.sum(mask.astype(jnp.uint8) * weights, axis=-1, dtype=jnp.uint8)


def compute_loadout_stats(
    element_mask: jnp.ndarray,
    balance_mode: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Branchlessly compute (power_scale, max_hp, energy_regen) from element_mask bool[..., 4].

    Spec Section 2.1:
      competitive (0):
        1 elem -> (1.00, 100.0, 12.0)
        2 elem -> (0.86, 100.0, 12.0)
        3 elem -> (0.78, 100.0, 12.0)
        4 elem -> (0.72, 100.0, 12.0)
      unbound_avatar (1):
        1..3 elem -> same as competitive
        4 elem -> (1.00, 145.0, 16.0)
    """
    n_elem = jnp.clip(jnp.sum(element_mask.astype(jnp.int32), axis=-1), 1, 4)
    comp_power_table = jnp.array([1.00, 0.86, 0.78, 0.72], dtype=jnp.float32)
    power_scale = comp_power_table[n_elem - 1]
    max_hp = jnp.full_like(power_scale, 100.0)
    energy_regen = jnp.full_like(power_scale, 12.0)

    is_unbound_avatar = (balance_mode == BALANCE_UNBOUND_AVATAR) & (n_elem == 4)
    power_scale = jnp.where(is_unbound_avatar, 1.00, power_scale)
    max_hp = jnp.where(is_unbound_avatar, 145.0, max_hp)
    energy_regen = jnp.where(is_unbound_avatar, 16.0, energy_regen)
    return power_scale, max_hp, energy_regen


class EnvConfig(NamedTuple):
    """Static-shape JAX PyTree configuration for the Kinetix arena simulator."""

    balance_mode: jnp.ndarray = jnp.int32(BALANCE_COMPETITIVE)
    max_ticks: jnp.ndarray = jnp.int32(MAX_TICKS)
    dt: jnp.ndarray = jnp.float32(DT)
    gravity: jnp.ndarray = jnp.float32(GRAVITY)
    shrine_activate_tick: jnp.ndarray = jnp.int32(300)
    shrine_respawn_ticks: jnp.ndarray = jnp.int32(400)
    shrine_hold_ticks: jnp.ndarray = jnp.int32(40)
    shrine_energy_bonus: jnp.ndarray = jnp.float32(25.0)
    shrine_heal_frac: jnp.ndarray = jnp.float32(0.12)
    shrine_empower_ticks: jnp.ndarray = jnp.int32(100)
    shrine_empower_mult: jnp.ndarray = jnp.float32(1.20)
    storm_start_tick: jnp.ndarray = jnp.int32(1200)
    storm_end_tick: jnp.ndarray = jnp.int32(1800)
    storm_start_radius: jnp.ndarray = jnp.float32(R_ARENA)
    storm_end_radius: jnp.ndarray = jnp.float32(3.5)
    reward_damage_scale: jnp.ndarray = jnp.float32(0.01)
    reward_ko_bonus: jnp.ndarray = jnp.float32(1.0)
    reward_win_bonus: jnp.ndarray = jnp.float32(2.0)
    reward_shrine_bonus: jnp.ndarray = jnp.float32(0.25)
    reward_reaction_bonus: jnp.ndarray = jnp.float32(0.0)
    reward_hp_delta_scale: jnp.ndarray = jnp.float32(1.0)
    reward_draw_penalty: jnp.ndarray = jnp.float32(-0.5)
    reward_blind_cast_penalty: jnp.ndarray = jnp.float32(0.0)
    reward_hit_confirm: jnp.ndarray = jnp.float32(0.0)
    reward_engage_shaping: jnp.ndarray = jnp.float32(0.0)
    arena_radius: jnp.ndarray = jnp.float32(R_ARENA)
    enable_monoliths: jnp.ndarray = jnp.bool_(True)
    plinth_height: jnp.ndarray = jnp.float32(PLINTH_HEIGHT)
    spawn_dist_min: jnp.ndarray = jnp.float32(0.0)
    spawn_dist_max: jnp.ndarray = jnp.float32(0.0)


def default_config(balance_mode: int = BALANCE_COMPETITIVE) -> EnvConfig:
    """Create a default EnvConfig with the chosen balance_mode."""
    return EnvConfig(balance_mode=jnp.int32(balance_mode))


def curriculum_env_config(stage: str, balance_mode: int = BALANCE_COMPETITIVE) -> EnvConfig:
    """Return shape-compatible arena and reward presets for progressive training."""
    presets = {
        "stage0": dict(arena_radius=11.0, enable_monoliths=False, plinth_height=0.0,
                       shrine_activate_tick=9999, spawn_dist_min=6.0, spawn_dist_max=7.5,
                       max_ticks=600, storm_start_tick=9999, storm_end_tick=9999,
                       storm_start_radius=11.0, reward_blind_cast_penalty=0.003,
                       reward_hit_confirm=0.02, reward_engage_shaping=0.01),
        "stage1": dict(arena_radius=16.0, enable_monoliths=True, plinth_height=1.2,
                       shrine_activate_tick=300, spawn_dist_min=10.0, spawn_dist_max=16.0,
                       max_ticks=1200, storm_start_tick=1200, storm_end_tick=1800,
                       reward_blind_cast_penalty=0.001, reward_hit_confirm=0.005,
                       reward_engage_shaping=0.003),
        "stage2": dict(arena_radius=16.0, enable_monoliths=True, plinth_height=1.2,
                       shrine_activate_tick=300, spawn_dist_min=0.0, spawn_dist_max=0.0,
                       max_ticks=1800, storm_start_tick=1200, storm_end_tick=1800,
                       reward_blind_cast_penalty=0.0, reward_hit_confirm=0.0,
                       reward_engage_shaping=0.0),
    }
    if stage not in presets:
        raise ValueError(f"Unknown curriculum stage: {stage!r}")
    config = default_config(balance_mode)
    return config._replace(**{
        name: jnp.asarray(value, dtype=getattr(config, name).dtype)
        for name, value in presets[stage].items()
    })
