"""Element-flavored core verbs and 4x3 signature ability tables (pure branchless JAX)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from kinetix.sim.config import (
    ELEM_AIR,
    ELEM_EARTH,
    ELEM_FIRE,
    ELEM_PRISMATIC,
    ELEM_WATER,
    RANGE_TIER_DISTANCES,
    VERB_AIR_2,
    VERB_EARTH_2,
    VERB_FIRE_3,
    VERB_WATER_3,
)

# Per-verb static tables (length 16)
# -1 = core verb (available to all loadouts); 0..3 = requires Fire/Water/Earth/Air
VERB_REQUIRED_ELEM = jnp.array(
    [-1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=jnp.int8
)

VERB_ENERGY_COST = jnp.array(
    [
        0.0,  # 0 IDLE
        4.0,  # 1 PRIMARY (generates energy on hit)
        12.0,  # 2 DASH
        8.0,  # 3 GUARD_OR_CANCEL (0 cost on feint cancel)
        15.0,  # 4 FIRE_1 Fireball
        20.0,  # 5 FIRE_2 Flame Sweep
        30.0,  # 6 FIRE_3 Inferno Drop
        14.0,  # 7 WATER_1 Frost Lance
        22.0,  # 8 WATER_2 Tidal Surge
        26.0,  # 9 WATER_3 Mist Prison
        16.0,  # 10 EARTH_1 Stone Shard
        20.0,  # 11 EARTH_2 Earthen Pillar
        28.0,  # 12 EARTH_3 Seismic Slam
        14.0,  # 13 AIR_1 Gale Crescent
        22.0,  # 14 AIR_2 Updraft Vortex
        26.0,  # 15 AIR_3 Tempest Gust
    ],
    dtype=jnp.float32,
)

VERB_STARTUP_TICKS = jnp.array(
    [
        0,  # 0 IDLE
        2,  # 1 PRIMARY
        0,  # 2 DASH (instant)
        0,  # 3 GUARD_OR_CANCEL (instant)
        3,  # 4 FIRE_1
        3,  # 5 FIRE_2
        7,  # 6 FIRE_3 (feintable)
        2,  # 7 WATER_1
        4,  # 8 WATER_2
        6,  # 9 WATER_3 (feintable)
        4,  # 10 EARTH_1
        4,  # 11 EARTH_2
        7,  # 12 EARTH_3 (feintable)
        2,  # 13 AIR_1
        4,  # 14 AIR_2
        6,  # 15 AIR_3 (feintable)
    ],
    dtype=jnp.int16,
)

VERB_RECOVERY_TICKS = jnp.array(
    [
        0,  # 0 IDLE
        3,  # 1 PRIMARY (overridden by core-verb blend)
        2,  # 2 DASH
        2,  # 3 GUARD_OR_CANCEL
        3,  # 4 FIRE_1
        4,  # 5 FIRE_2
        5,  # 6 FIRE_3
        3,  # 7 WATER_1
        4,  # 8 WATER_2
        4,  # 9 WATER_3
        4,  # 10 EARTH_1
        4,  # 11 EARTH_2
        6,  # 12 EARTH_3
        2,  # 13 AIR_1
        4,  # 14 AIR_2
        5,  # 15 AIR_3
    ],
    dtype=jnp.int16,
)

VERB_COOLDOWN_TICKS = jnp.array(
    [
        0,  # 0 IDLE
        6,  # 1 PRIMARY (0.3s)
        40,  # 2 DASH (2.0s)
        50,  # 3 GUARD_OR_CANCEL (2.5s)
        28,  # 4 FIRE_1 (1.4s)
        55,  # 5 FIRE_2 (2.75s)
        110,  # 6 FIRE_3 (5.5s)
        24,  # 7 WATER_1 (1.2s)
        65,  # 8 WATER_2 (3.25s)
        100,  # 9 WATER_3 (5.0s)
        32,  # 10 EARTH_1 (1.6s)
        70,  # 11 EARTH_2 (3.5s)
        110,  # 12 EARTH_3 (5.5s)
        24,  # 13 AIR_1 (1.2s)
        65,  # 14 AIR_2 (3.25s)
        100,  # 15 AIR_3 (5.0s)
    ],
    dtype=jnp.int16,
)

VERB_IS_AIMED = jnp.array([v not in (0, 2, 12) for v in range(16)], dtype=jnp.bool_)

VERB_IS_GROUND_TARGETED = jnp.array(
    [
        v in (VERB_FIRE_3, VERB_WATER_3, VERB_EARTH_2, VERB_AIR_2)
        for v in range(16)
    ],
    dtype=jnp.bool_,
)

RANGE_TIERS = jnp.array(RANGE_TIER_DISTANCES, dtype=jnp.float32)

# Core constants
DASH_DURATION_TICKS: int = 6  # 0.30s
GUARD_DURATION_TICKS: int = 8  # 0.40s
AIR_PARRY_WINDOW_TICKS: int = 3  # First 3 ticks of guard deflect projectiles
FEINT_MIN_STARTUP_TICK: int = 2
FEINT_RECOVERY_TICKS: int = 2


class CoreVerbParams(NamedTuple):
    """Branchless element-flavored parameters for PRIMARY, DASH, and GUARD."""

    # PRIMARY
    primary_speed: jnp.ndarray  # float32[...]
    primary_damage: jnp.ndarray  # float32[...]
    primary_radius: jnp.ndarray  # float32[...]
    primary_ttl: jnp.ndarray  # int16[...]
    primary_knockback: jnp.ndarray  # float32[...]
    primary_energy_gain: jnp.ndarray  # float32[...]
    primary_recovery: jnp.ndarray  # int16[...]
    primary_applies_wet: jnp.ndarray  # bool[...]
    primary_guard_chip: jnp.ndarray  # bool[...]
    primary_elem_id: jnp.ndarray  # uint8[...]

    # DASH
    dash_distance: jnp.ndarray  # float32[...]
    dash_speed: jnp.ndarray  # float32[...]
    dash_iframe_ticks: jnp.ndarray  # int16[...]
    dash_vz: jnp.ndarray  # float32[...]
    dash_ember_trail: jnp.ndarray  # bool[...]
    dash_cleanse_wake: jnp.ndarray  # bool[...]
    dash_armored_barge: jnp.ndarray  # bool[...]

    # GUARD
    guard_block_frac: jnp.ndarray  # float32[...]
    guard_omnidirectional: jnp.ndarray  # bool[...]
    guard_thermal_pulse: jnp.ndarray  # bool[...]
    guard_heal_hp: jnp.ndarray  # float32[...]
    guard_refund_energy: jnp.ndarray  # float32[...]
    guard_zero_kb_armor: jnp.ndarray  # bool[...]
    guard_can_parry: jnp.ndarray  # bool[...]


def compute_core_verb_params(element_mask: jnp.ndarray) -> CoreVerbParams:
    """Derive all core-verb mechanics branchlessly from element_mask bool[..., 4]."""
    w = element_mask.astype(jnp.float32)
    n_elem = jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), 1.0)
    wn = w / n_elem

    has_fire = element_mask[..., ELEM_FIRE]
    has_water = element_mask[..., ELEM_WATER]
    has_earth = element_mask[..., ELEM_EARTH]
    has_air = element_mask[..., ELEM_AIR]
    is_avatar = jnp.all(element_mask, axis=-1)

    # PRIMARY: Fire=Ember Bolt, Water=Aqua Dart, Earth=Slate Lob, Air=Zephyr Snap
    primary_speed = jnp.sum(wn * jnp.array([21.0, 22.0, 15.5, 27.0], dtype=jnp.float32), axis=-1)
    primary_damage = jnp.sum(wn * jnp.array([11.5, 8.5, 10.5, 8.0], dtype=jnp.float32), axis=-1)
    primary_radius = jnp.sum(wn * jnp.array([0.32, 0.26, 0.42, 0.28], dtype=jnp.float32), axis=-1)
    primary_ttl = jnp.round(
        jnp.sum(wn * jnp.array([12.0, 16.0, 13.0, 12.0], dtype=jnp.float32), axis=-1)
    ).astype(jnp.int16)
    primary_knockback = jnp.sum(wn * jnp.array([2.5, 1.5, 5.0, 2.0], dtype=jnp.float32), axis=-1)
    primary_energy_gain = jnp.sum(
        wn * jnp.array([7.0, 7.0, 10.0, 6.0], dtype=jnp.float32), axis=-1
    )
    primary_recovery = jnp.round(
        jnp.sum(wn * jnp.array([3.0, 3.0, 4.0, 2.0], dtype=jnp.float32), axis=-1)
    ).astype(jnp.int16)
    first_elem = jnp.argmax(element_mask.astype(jnp.int32), axis=-1).astype(jnp.uint8)
    primary_elem_id = jnp.where(is_avatar, jnp.uint8(ELEM_PRISMATIC), first_elem)

    # DASH: Fire=Blaze Step(3.6m), Water=Tide Slip(3.4m,+1 i-frame), Earth=Quake Lunge(2.7m), Air=Gale Vault(4.0m, vz=5.5)
    dash_distance = jnp.sum(wn * jnp.array([3.6, 3.4, 2.7, 4.0], dtype=jnp.float32), axis=-1)
    dash_speed = dash_distance / (DASH_DURATION_TICKS * 0.05)
    dash_iframe_ticks = (2 + has_water.astype(jnp.int16)).astype(jnp.int16)
    dash_vz = jnp.where(has_air, 5.5, 0.0).astype(jnp.float32)

    # GUARD: Fire=70%+pulse, Water=75%+heal/energy, Earth=85%+0kb/armor, Air=70%+parry, Avatar=80% omni
    base_block = jnp.sum(wn * jnp.array([0.70, 0.75, 0.85, 0.70], dtype=jnp.float32), axis=-1)
    guard_block_frac = jnp.where(is_avatar, 0.80, base_block)
    water_scale = 0.65 + 0.35 * wn[..., ELEM_WATER]
    guard_heal_hp = jnp.where(has_water, 5.0 * water_scale, 0.0).astype(jnp.float32)
    guard_refund_energy = jnp.where(has_water, 8.0 * water_scale, 0.0).astype(jnp.float32)

    return CoreVerbParams(
        primary_speed=primary_speed,
        primary_damage=primary_damage,
        primary_radius=primary_radius,
        primary_ttl=primary_ttl,
        primary_knockback=primary_knockback,
        primary_energy_gain=primary_energy_gain,
        primary_recovery=primary_recovery,
        primary_applies_wet=has_water,
        primary_guard_chip=has_earth,
        primary_elem_id=primary_elem_id,
        dash_distance=dash_distance,
        dash_speed=dash_speed,
        dash_iframe_ticks=dash_iframe_ticks,
        dash_vz=dash_vz,
        dash_ember_trail=has_fire,
        dash_cleanse_wake=has_water,
        dash_armored_barge=has_earth,
        guard_block_frac=guard_block_frac,
        guard_omnidirectional=is_avatar,
        guard_thermal_pulse=has_fire,
        guard_heal_hp=guard_heal_hp,
        guard_refund_energy=guard_refund_energy,
        guard_zero_kb_armor=has_earth,
        guard_can_parry=has_air,
    )
