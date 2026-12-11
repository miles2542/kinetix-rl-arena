"""Combat mechanics tests: 15 loadouts, core verbs, feint-cancel, 12 abilities, 6 reactions, modes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kinetix.sim import (
    Action,
    BALANCE_COMPETITIVE,
    BALANCE_UNBOUND_AVATAR,
    ELEM_AIR,
    ELEM_EARTH,
    ELEM_FIRE,
    ELEM_WATER,
    REACTION_DUST_DEVIL,
    REACTION_FIRESTORM,
    REACTION_MAGMA_FRACTURE,
    REACTION_SHATTER,
    REACTION_SQUALL,
    REACTION_STEAM_VEIL,
    compute_core_verb_params,
    compute_loadout_stats,
    default_config,
    get_action_mask,
    loadout_name,
    make_element_masks_1v1,
    make_element_masks_2v2,
    mask_int_to_bool4,
    reset,
    step,
)
from kinetix.sim.config import (
    EVENT_FEINT_CANCEL,
    EVENT_REACTION,
    PROJ_FLAG_FIRESTORM,
    PROJ_FLAG_REFLECTED,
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
    ZONE_DUST_DEVIL,
    ZONE_FIRE_TRAIL,
    ZONE_MIST,
    ZONE_MOLTEN,
    ZONE_STEAM,
    ZONE_VORTEX,
    ZONE_WATER_WAKE,
)
from kinetix.sim.reactions import spawn_dynamic_pillar, spawn_projectile, spawn_zone


@pytest.mark.parametrize('verb', [VERB_AIR_2, VERB_DASH])
def test_air_launches_require_ground(verb):
    cfg = default_config()
    state = reset(jax.random.PRNGKey(93), make_element_masks_1v1(8, 1), config=cfg)
    f = state.fighters._replace(
        pos=state.fighters.pos.at[0, 2].set(3.0),
        vel=state.fighters.vel.at[0, 2].set(-1.0),
    )
    if verb == VERB_AIR_2:
        f = f._replace(cast_ability=f.cast_ability.at[0].set(verb), cast_startup=f.cast_startup.at[0].set(1), cast_range_tier=f.cast_range_tier.at[0].set(0))
    result, _, _, _ = step(state._replace(fighters=f), _act(v0=verb if verb == VERB_DASH else 0), cfg)
    assert float(result.fighters.vel[0, 2]) == pytest.approx(-1.6)
    assert float(result.fighters.pos[0, 2]) < 3.0


@pytest.mark.parametrize('verb', [VERB_EARTH_2, VERB_EARTH_3, VERB_AIR_3, VERB_FIRE_3])
@pytest.mark.parametrize('target_z, expect_hit', [(0.0, True), (4.5, False)])
def test_area_hits_respect_elevation(verb, target_z, expect_hit):
    from kinetix.sim.config import ZONE_INFERNO_TELEGRAPH

    cfg = default_config()
    state = reset(jax.random.PRNGKey(94), make_element_masks_1v1(15, 2), config=cfg)
    f = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([0.0, 0.0, 0.0])).at[2].set(jnp.array([1.4, 0.0, target_z])),
        cast_ability=state.fighters.cast_ability.at[0].set(verb),
        cast_startup=state.fighters.cast_startup.at[0].set(1),
        cast_range_tier=state.fighters.cast_range_tier.at[0].set(0),
    )
    state = state._replace(fighters=f)
    if verb == VERB_FIRE_3:
        state = state._replace(fighters=f._replace(cast_ability=f.cast_ability.at[0].set(0)), zones=spawn_zone(
            state.zones, jnp.bool_(True), jnp.zeros(3), jnp.zeros(2), jnp.float32(2.8), jnp.float32(2.5),
            jnp.uint8(ZONE_INFERNO_TELEGRAPH), jnp.uint8(ELEM_FIRE), jnp.int8(0), jnp.int8(0), jnp.int16(1), jnp.float32(1.0),
        ))
    result, _, _, _ = step(state, _act(), cfg)
    assert (float(result.fighters.hp[2]) < 100.0) == expect_hit


def test_seismic_slam_cannot_hit_ground_from_above():
    cfg = default_config()
    state = reset(jax.random.PRNGKey(102), make_element_masks_1v1(4, 2), config=cfg)
    f = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([0.0, 0.0, 3.0])).at[2].set(jnp.array([1.4, 0.0, 0.0])),
        cast_ability=state.fighters.cast_ability.at[0].set(VERB_EARTH_3),
        cast_startup=state.fighters.cast_startup.at[0].set(1),
    )
    result, _, _, _ = step(state._replace(fighters=f), _act(), cfg)
    assert float(result.fighters.hp[2]) == 100.0


def test_hp_fraction_reward_is_zero_sum_and_excludes_storm():
    cfg = default_config(balance_mode=BALANCE_UNBOUND_AVATAR)
    state = reset(jax.random.PRNGKey(95), make_element_masks_1v1(15, 1), config=cfg)
    state = state._replace(fighters=state.fighters._replace(
        ignited_ticks=state.fighters.ignited_ticks.at[0].set(20),
        ignited_dps=state.fighters.ignited_dps.at[0].set(10.0),
        ignited_src=state.fighters.ignited_src.at[0].set(2),
    ))
    result, reward, _, _ = step(state, _act(), cfg)
    expected = float(result.fighters.hp[0] - state.fighters.hp[0]) / 145.0
    np.testing.assert_allclose(np.asarray(reward)[[0, 2]], [expected, -expected], atol=1e-7)
    storm_cfg = cfg._replace(storm_start_tick=jnp.int32(0), storm_start_radius=jnp.float32(5.0), storm_end_radius=jnp.float32(5.0))
    result_storm, storm_reward, _, _ = step(state, _act(), storm_cfg)
    assert float(result_storm.fighters.hp[2]) < float(result.fighters.hp[2])
    storm_loss = (result.fighters.hp - result_storm.fighters.hp) / result.fighters.max_hp
    np.testing.assert_allclose(storm_reward, reward - 0.5 * storm_loss, atol=1e-7)


def test_draw_penalty_and_primary_miss_energy_cost():
    from kinetix.sim.abilities import VERB_ENERGY_COST

    cfg = default_config()
    state = reset(jax.random.PRNGKey(96), make_element_masks_1v1(1, 2), config=cfg)
    result, _, _, _ = step(state, _act(v0=VERB_PRIMARY), cfg)
    assert float(VERB_ENERGY_COST[VERB_PRIMARY]) == 4.0
    assert float(result.fighters.energy[0]) == pytest.approx(46.6, abs=1e-5)
    _, reward, done, _ = step(state, _act(), cfg._replace(max_ticks=jnp.int32(1)))
    assert bool(done)
    np.testing.assert_array_equal(reward, [-0.5, 0.0, -0.5, 0.0])


def test_world_reaction_telemetry_has_no_farming_reward():
    cfg = default_config()
    state = reset(jax.random.PRNGKey(97), make_element_masks_1v1(12, 1), config=cfg)
    state = state._replace(
        pillars=spawn_dynamic_pillar(state.pillars, jnp.bool_(True), jnp.zeros(2), jnp.int8(0), jnp.int8(0)),
        zones=spawn_zone(state.zones, jnp.bool_(True), jnp.array([0.5, 0.0, 0.0]), jnp.zeros(2),
                         jnp.float32(3.0), jnp.float32(2.6), jnp.uint8(ZONE_VORTEX), jnp.uint8(ELEM_AIR),
                         jnp.int8(0), jnp.int8(0), jnp.int16(30), jnp.float32(1.0)),
    )
    _, reward, _, info = step(state, _act(), cfg)
    events = info.events
    assert bool(jnp.any(events.valid & (events.event_type == EVENT_REACTION) & (events.dst == -1)))
    assert int(jnp.sum(info.reactions_triggered)) > 0
    np.testing.assert_array_equal(reward, jnp.zeros(4))


@pytest.mark.parametrize('guarded', [False, True])
@pytest.mark.parametrize('record_events', [False, True])
def test_hit_confirm_reward_requires_unguarded_hit(guarded, record_events):
    cfg = default_config()._replace(reward_hp_delta_scale=jnp.float32(0.0), reward_hit_confirm=jnp.float32(0.25))
    state = reset(jax.random.PRNGKey(98), make_element_masks_1v1(1, 2), config=cfg)
    f = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([-3.0, 0.0, 0.0])).at[2].set(jnp.zeros(3)),
        guard_ticks=state.fighters.guard_ticks.at[2].set(5 if guarded else 0),
    )
    state = state._replace(fighters=f, projectiles=spawn_projectile(
        state.projectiles, jnp.bool_(True), jnp.array([-1.0, 0.0, 0.9]), jnp.array([20.0, 0.0, 0.0]),
        jnp.float32(0.3), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_PRIMARY),
        jnp.float32(10.0), jnp.float32(0.0), jnp.int16(5), jnp.uint8(0),
    ))
    _, reward, _, _ = step(state, _act(), cfg, record_events=record_events)
    np.testing.assert_array_equal(reward, [0.0 if guarded else 0.25, 0.0, 0.0, 0.0])


@pytest.mark.parametrize('bearing, obstacle, expected', [
    (0.0, 'none', 0.0), (np.pi, 'none', -0.2), (0.0, 'pillar', -0.2), (0.0, 'wall', -0.2),
])
def test_blind_cast_penalty_checks_bearing_and_nearby_geometry(bearing, obstacle, expected):
    cfg = default_config()._replace(reward_blind_cast_penalty=jnp.float32(0.2), reward_hp_delta_scale=jnp.float32(0.0))
    state = reset(jax.random.PRNGKey(99), make_element_masks_1v1(1, 2), config=cfg)
    origin = 15.0 if obstacle == 'wall' else 0.0
    f = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([origin, 0.0, 0.0])).at[2].set(jnp.array([origin + 5.0, 0.0, 0.0])),
        los_mask=jnp.ones((4, 4), dtype=jnp.bool_),
        cast_ability=state.fighters.cast_ability.at[0].set(VERB_PRIMARY),
        cast_startup=state.fighters.cast_startup.at[0].set(1),
        cast_aim=state.fighters.cast_aim.at[0].set(bearing),
    )
    pillars = state.pillars
    if obstacle == 'pillar':
        pillars = spawn_dynamic_pillar(pillars, jnp.bool_(True), jnp.array([2.0, 0.0]), jnp.int8(2), jnp.int8(1))
    _, reward, _, _ = step(state._replace(fighters=f, pillars=pillars), _act(), cfg)
    assert float(reward[0]) == pytest.approx(expected)


def test_engagement_shaping_is_potential_delta_and_stops_at_terminal():
    cfg = default_config()._replace(reward_engage_shaping=jnp.float32(0.1))
    state = reset(jax.random.PRNGKey(100), make_element_masks_1v1(1, 2), config=cfg)
    result, reward, _, _ = step(state, _act(m0=1), cfg)
    before = np.linalg.norm(np.asarray(state.fighters.pos[0, :2] - state.fighters.pos[2, :2]))
    after = np.linalg.norm(np.asarray(result.fighters.pos[0, :2] - result.fighters.pos[2, :2]))
    np.testing.assert_allclose(np.asarray(reward)[[0, 2]], 0.1 * (before - after), atol=1e-6)
    terminal, reward, _, _ = step(state, _act(m0=1), cfg._replace(max_ticks=jnp.int32(1)))
    np.testing.assert_array_equal(reward, [-0.5, 0.0, -0.5, 0.0])
    _, reward, _, _ = step(terminal, _act(m0=1), cfg)
    np.testing.assert_array_equal(reward, jnp.zeros(4))


def test_target_relative_polar_aim_covers_world_bearings():
    from kinetix.sim.config import NUM_AIM, POLAR_AIM_OFFSETS_RAD, angle_to_polar_aim_bin
    from kinetix.sim.obs import compute_reference_bearing

    cfg = default_config()
    state = reset(jax.random.PRNGKey(910), make_element_masks_1v1(1, 2), config=cfg)
    ref, _, _ = compute_reference_bearing(state.fighters)
    bins = jnp.arange(NUM_AIM, dtype=jnp.int32)
    actions = Action(jnp.zeros((NUM_AIM, 4), dtype=jnp.int32), jnp.broadcast_to(bins[:, None], (NUM_AIM, 4)), jnp.zeros((NUM_AIM, 4), dtype=jnp.int32), jnp.zeros((NUM_AIM, 4), dtype=jnp.int32))
    states, _, _, _ = jax.jit(jax.vmap(lambda a: step(state, a, cfg)))(actions)
    expected = jnp.mod(ref[None, :] + POLAR_AIM_OFFSETS_RAD[:, None], 2 * jnp.pi)
    np.testing.assert_allclose(states.fighters.aim[:, [0, 2]], expected[:, [0, 2]], atol=1e-6)
    np.testing.assert_allclose(states.fighters.aim[16, [0, 2]], jnp.mod(ref[jnp.array([0, 2])], 2 * jnp.pi), atol=1e-6)
    assert states.fighters.aim.dtype == jnp.float32
    assert bool(jnp.all((states.fighters.aim >= 0) & (states.fighters.aim < 2 * jnp.pi)))
    assert float(POLAR_AIM_OFFSETS_RAD[-1] - POLAR_AIM_OFFSETS_RAD[0]) == pytest.approx(2 * np.pi)
    recovered = angle_to_polar_aim_bin(expected[:, 0], ref[0])
    np.testing.assert_allclose(jnp.cos(POLAR_AIM_OFFSETS_RAD[recovered]), jnp.cos(POLAR_AIM_OFFSETS_RAD), atol=1e-6)


def _act(v0=0, v2=0, m0=0, m2=0, a0=16, a2=16, t0=1, t2=1) -> Action:
    return Action(
        move=jnp.array([m0, 0, m2, 0], dtype=jnp.int32),
        aim=jnp.array([a0, 0, a2, 0], dtype=jnp.int32),
        verb=jnp.array([v0, 0, v2, 0], dtype=jnp.int32),
        range_tier=jnp.array([t0, 0, t2, 0], dtype=jnp.int32),
    )


def _has_reaction(info, rx_id: int) -> bool:
    valid = np.asarray(info.events.valid)
    et = np.asarray(info.events.event_type)
    rx = np.asarray(info.events.reaction_id)
    return bool(np.any(valid & (et == EVENT_REACTION) & (rx == rx_id)))


def test_all_15_loadouts_and_dual_balance_modes():
    comp_expected = {1: (1.00, 100.0, 12.0), 2: (0.88, 100.0, 12.0), 3: (0.82, 100.0, 12.0), 4: (0.78, 100.0, 12.0)}
    for m in range(1, 16):
        b4 = mask_int_to_bool4(m)
        n = int(jnp.sum(b4))
        ps_c, hp_c, er_c = compute_loadout_stats(b4, jnp.int32(BALANCE_COMPETITIVE))
        ps_u, hp_u, er_u = compute_loadout_stats(b4, jnp.int32(BALANCE_UNBOUND_AVATAR))
        exp_ps, exp_hp, exp_er = comp_expected[n]
        assert abs(float(ps_c) - exp_ps) < 1e-5
        assert abs(float(hp_c) - exp_hp) < 1e-5
        assert abs(float(er_c) - exp_er) < 1e-5
        if n < 4:
            assert abs(float(ps_u) - exp_ps) < 1e-5
            assert abs(float(hp_u) - exp_hp) < 1e-5
        else:
            assert loadout_name(m) == "Avatar"
            assert abs(float(ps_u) - 1.00) < 1e-5
            assert abs(float(hp_u) - 145.0) < 1e-5
            assert abs(float(er_u) - 16.0) < 1e-5

        core = compute_core_verb_params(b4)
        assert float(core.dash_distance) >= 3.2 - 1e-5
        assert float(core.guard_block_frac) >= 0.95 - 1e-5


def test_element_flavored_dashes_and_guards():
    cfg = default_config()

    # Fire Dash -> spawns ZONE_FIRE_TRAIL
    s_fire = reset(jax.random.PRNGKey(0), make_element_masks_1v1(0x01, 0x02), config=cfg)
    s_fire, _, _, _ = step(s_fire, _act(v0=VERB_DASH, m0=1), cfg)
    assert bool(jnp.any(s_fire.zones.active & (s_fire.zones.kind == ZONE_FIRE_TRAIL)))

    # Water Dash -> 3 i-frames, cleanses Ignited, spawns ZONE_WATER_WAKE
    s_wat = reset(jax.random.PRNGKey(0), make_element_masks_1v1(0x02, 0x01), config=cfg)
    s_wat = s_wat._replace(fighters=s_wat.fighters._replace(ignited_ticks=s_wat.fighters.ignited_ticks.at[0].set(30)))
    s_wat, _, _, _ = step(s_wat, _act(v0=VERB_DASH, m0=1), cfg)
    assert int(s_wat.fighters.iframe_ticks[0]) == 3
    assert int(s_wat.fighters.ignited_ticks[0]) == 0
    assert bool(jnp.any(s_wat.zones.active & (s_wat.zones.kind == ZONE_WATER_WAKE)))

    # Air Dash -> Gale Vault vertical hop clears 1.0m pillar
    s_air = reset(jax.random.PRNGKey(0), make_element_masks_1v1(0x08, 0x04), config=cfg)
    s_air, _, _, _ = step(s_air, _act(v0=VERB_DASH, m0=1), cfg)
    max_z = float(s_air.fighters.pos[0, 2])
    for _ in range(15):
        s_air, _, _, _ = step(s_air, _act(), cfg)
        max_z = max(max_z, float(s_air.fighters.pos[0, 2]))
    assert max_z > 1.05, f"Air Gale Vault must clear 1.0m Earth pillar (peaked at {max_z:.2f}m)"

    # Air Guard -> Vortex Parry deflects incoming projectile in first 3 ticks
    s_parry = reset(jax.random.PRNGKey(0), make_element_masks_1v1(0x08, 0x01), config=cfg)
    s_parry = s_parry._replace(
        fighters=s_parry.fighters._replace(pos=s_parry.fighters.pos.at[0].set(jnp.array([0.0, 0.0, 0.0])))
    )
    s_parry = s_parry._replace(
        projectiles=spawn_projectile(
            s_parry.projectiles, jnp.bool_(True), jnp.array([1.2, 0.0, 0.9]), jnp.array([-20.0, 0.0, 0.0]),
            jnp.float32(0.4), jnp.int8(2), jnp.int8(1), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_FIRE_1),
            jnp.float32(16.0), jnp.float32(4.0), jnp.int16(15), jnp.uint8(0),
        )
    )
    s_parry, _, _, _ = step(s_parry, _act(v0=VERB_GUARD_OR_CANCEL, a0=16), cfg)
    assert int(s_parry.projectiles.team[0]) == 0
    assert bool(int(s_parry.projectiles.flags[0]) & PROJ_FLAG_REFLECTED)
    assert float(s_parry.projectiles.vel[0, 0]) > 0.0


def test_reactive_feint_cancel():
    cfg = default_config()
    state = reset(jax.random.PRNGKey(0), make_element_masks_1v1(0x01, 0x02), config=cfg)
    # Give plenty of energy
    state = state._replace(fighters=state.fighters._replace(energy=jnp.full((4,), 80.0)))
    # Tick 1: start FIRE_3 (startup=7, cost=30, cd=110)
    state, _, _, _ = step(state, _act(v0=VERB_FIRE_3, t0=2), cfg)
    assert int(state.fighters.cast_ability[0]) == VERB_FIRE_3
    assert int(state.fighters.cast_timer[0]) == 1
    # At cast_timer==1, feint is NOT yet allowed (needs >= 2)
    assert not bool(get_action_mask(state).verb[0, VERB_GUARD_OR_CANCEL])

    # Tick 2: advance startup to cast_timer == 2
    state, _, _, _ = step(state, _act(), cfg)
    assert int(state.fighters.cast_timer[0]) == 2
    assert bool(get_action_mask(state).verb[0, VERB_GUARD_OR_CANCEL])

    energy_before = float(state.fighters.energy[0])
    cd_before = int(state.fighters.cooldowns[0, VERB_FIRE_3])

    # Tick 3: trigger FEINT_CANCEL!
    state, _, _, info = step(state, _act(v0=VERB_GUARD_OR_CANCEL), cfg)
    assert bool(info.feint_cancels[0])
    assert int(state.fighters.cast_ability[0]) == 0
    assert int(state.fighters.recovery_ticks[0]) == 1
    assert float(state.fighters.energy[0]) > energy_before + 14.0  # ~15 energy refunded + regen
    assert int(state.fighters.cooldowns[0, VERB_FIRE_3]) <= cd_before // 2
    assert bool(np.any(np.asarray(info.events.valid) & (np.asarray(info.events.event_type) == EVENT_FEINT_CANCEL)))


def test_all_12_signature_abilities_execute():
    cfg = default_config()
    # Avatar vs Avatar has all 12 signatures unlocked
    for verb in range(VERB_FIRE_1, VERB_AIR_3 + 1):
        state = reset(jax.random.PRNGKey(verb), make_element_masks_1v1(0x0F, 0x0F), config=cfg)
        state = state._replace(
            fighters=state.fighters._replace(
                energy=jnp.full((4,), 100.0),
                pos=state.fighters.pos.at[0].set(jnp.array([-1.5, 0.0, 0.0])).at[2].set(jnp.array([1.5, 0.0, 0.0])),
            )
        )
        assert bool(get_action_mask(state).verb[0, verb]), f"Verb {verb} should be unmasked for Avatar"
        state, _, _, _ = step(state, _act(v0=verb, a0=16, t0=1), cfg)
        for _ in range(10):
            state, _, _, _ = step(state, _act(), cfg)
        # Verify cooldown was applied and no NaNs
        assert int(state.fighters.cooldowns[0, verb]) > 0
        assert not bool(jnp.isnan(state.fighters.hp[2]))


def test_all_6_cross_element_reactions():
    cfg = default_config()

    # 1. STEAM_VEIL (Fire projectile hitting Wet target)
    s = reset(jax.random.PRNGKey(1), make_element_masks_1v1(0x01, 0x02), config=cfg)
    s = s._replace(
        fighters=s.fighters._replace(
            pos=s.fighters.pos.at[2].set(jnp.array([0.0, 0.0, 0.0])),
            wet_ticks=s.fighters.wet_ticks.at[2].set(40),
        ),
        projectiles=spawn_projectile(
            s.projectiles, jnp.bool_(True), jnp.array([-1.0, 0.0, 0.9]), jnp.array([25.0, 0.0, 0.0]),
            jnp.float32(0.45), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_FIRE_1),
            jnp.float32(16.0), jnp.float32(4.0), jnp.int16(10), jnp.uint8(0),
        ),
    )
    s, _, _, info = step(s, _act(), cfg)
    assert _has_reaction(info, REACTION_STEAM_VEIL)
    assert bool(jnp.any(s.zones.active & (s.zones.kind == ZONE_STEAM)))

    # 2. MAGMA_FRACTURE (friendly Fireball melts a dynamic Earthen Pillar)
    s = reset(jax.random.PRNGKey(2), make_element_masks_1v1(0x01, 0x04), config=cfg)
    s = s._replace(
        pillars=spawn_dynamic_pillar(s.pillars, jnp.bool_(True), jnp.array([0.0, 0.0]), jnp.int8(0), jnp.int8(0)),
        projectiles=spawn_projectile(
            s.projectiles, jnp.bool_(True), jnp.array([-1.5, 0.0, 0.5]), jnp.array([30.0, 0.0, 0.0]),
            jnp.float32(0.45), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_FIRE_1),
            jnp.float32(16.0), jnp.float32(4.0), jnp.int16(10), jnp.uint8(0),
        ),
    )
    s, _, _, info = step(s, _act(), cfg)
    assert _has_reaction(info, REACTION_MAGMA_FRACTURE)
    assert not bool(s.pillars.active[4])  # Pillar melted!
    assert bool(jnp.any(s.zones.active & (s.zones.kind == ZONE_MOLTEN)))

    # 3. FIRESTORM (Air Vortex intersecting Fire projectile -> boosted radius/speed/dmg)
    s = reset(jax.random.PRNGKey(3), make_element_masks_1v1(0x09, 0x02), config=cfg)
    s = s._replace(
        zones=spawn_zone(
            s.zones, jnp.bool_(True), jnp.array([0.0, 0.0, 0.0]), jnp.zeros((2,)),
            jnp.float32(3.0), jnp.float32(2.6), jnp.uint8(ZONE_VORTEX), jnp.uint8(ELEM_AIR),
            jnp.int8(0), jnp.int8(0), jnp.int16(30), jnp.float32(1.0),
        ),
        projectiles=spawn_projectile(
            s.projectiles, jnp.bool_(True), jnp.array([0.0, 0.0, 0.9]), jnp.array([20.0, 0.0, 0.0]),
            jnp.float32(0.45), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_FIRE_1),
            jnp.float32(16.0), jnp.float32(4.0), jnp.int16(15), jnp.uint8(0),
        ),
    )
    s, _, _, info = step(s, _act(), cfg)
    assert _has_reaction(info, REACTION_FIRESTORM)
    assert bool(int(s.projectiles.flags[0]) & PROJ_FLAG_FIRESTORM)
    assert float(s.projectiles.radius[0]) > 0.65

    # 4. SHATTER (Earth hit on Wet target -> 16-tick stun + bonus damage)
    s = reset(jax.random.PRNGKey(4), make_element_masks_1v1(0x04, 0x02), config=cfg)
    s = s._replace(
        fighters=s.fighters._replace(
            pos=s.fighters.pos.at[2].set(jnp.array([0.0, 0.0, 0.0])),
            wet_ticks=s.fighters.wet_ticks.at[2].set(40),
        ),
        projectiles=spawn_projectile(
            s.projectiles, jnp.bool_(True), jnp.array([-1.0, 0.0, 0.9]), jnp.array([20.0, 0.0, 0.0]),
            jnp.float32(0.55), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_EARTH), jnp.uint8(VERB_EARTH_1),
            jnp.float32(19.0), jnp.float32(11.0), jnp.int16(10), jnp.uint8(0),
        ),
    )
    s, _, _, info = step(s, _act(), cfg)
    assert _has_reaction(info, REACTION_SHATTER)
    assert int(s.fighters.stunned_ticks[2]) == 16

    # 5. SQUALL (Air hit on Wet target -> spreads Wet + Chilled)
    s = reset(jax.random.PRNGKey(5), make_element_masks_1v1(0x08, 0x02), config=cfg)
    s = s._replace(
        fighters=s.fighters._replace(
            pos=s.fighters.pos.at[2].set(jnp.array([0.0, 0.0, 0.0])),
            wet_ticks=s.fighters.wet_ticks.at[2].set(30),
        ),
        projectiles=spawn_projectile(
            s.projectiles, jnp.bool_(True), jnp.array([-1.0, 0.0, 0.9]), jnp.array([24.0, 0.0, 0.0]),
            jnp.float32(0.85), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_AIR), jnp.uint8(VERB_AIR_1),
            jnp.float32(13.0), jnp.float32(4.5), jnp.int16(10), jnp.uint8(0),
        ),
    )
    s, _, _, info = step(s, _act(), cfg)
    assert _has_reaction(info, REACTION_SQUALL)
    assert int(s.fighters.chilled_ticks[2]) >= 35

    # 6. DUST_DEVIL (Air Vortex overlapping dynamic Earthen Pillar -> spawns moving ZONE_DUST_DEVIL)
    s = reset(jax.random.PRNGKey(6), make_element_masks_1v1(0x0C, 0x01), config=cfg)
    s = s._replace(
        pillars=spawn_dynamic_pillar(s.pillars, jnp.bool_(True), jnp.array([0.0, 0.0]), jnp.int8(0), jnp.int8(0)),
        zones=spawn_zone(
            s.zones, jnp.bool_(True), jnp.array([0.5, 0.0, 0.0]), jnp.zeros((2,)),
            jnp.float32(3.0), jnp.float32(2.6), jnp.uint8(ZONE_VORTEX), jnp.uint8(ELEM_AIR),
            jnp.int8(0), jnp.int8(0), jnp.int16(30), jnp.float32(1.0),
        ),
    )
    s, _, _, info = step(s, _act(), cfg)
    assert _has_reaction(info, REACTION_DUST_DEVIL)
    assert bool(jnp.any(s.zones.active & (s.zones.kind == ZONE_DUST_DEVIL)))


def test_shrine_capture_and_overtime_storm():
    cfg = default_config()
    s = reset(jax.random.PRNGKey(7), make_element_masks_1v1(0x01, 0x02), config=cfg)
    # Place slot 0 on Shrine at (0, 0), activate shrine immediately, reduce HP & energy to verify heal/bonus
    s = s._replace(
        fighters=s.fighters._replace(
            pos=s.fighters.pos.at[0].set(jnp.array([0.0, 0.0, 0.0])),
            hp=s.fighters.hp.at[0].set(60.0),
            energy=s.fighters.energy.at[0].set(10.0),
        ),
        objectives=s.objectives._replace(shrine_active=jnp.bool_(True), shrine_respawn_ticks=jnp.int16(0)),
    )
    captured = False
    for _ in range(42):
        s, _, _, info = step(s, _act(), cfg)
        if int(info.shrine_captured_by) == 0:
            captured = True
            break
    assert captured, "Uncontested hold for 40 ticks must capture Central Spirit Shrine"
    assert float(s.fighters.hp[0]) > 70.0
    assert int(s.fighters.empowered_ticks[0]) >= 95

    # Overtime Storm damage outside shrunk ring
    s_ot = s._replace(
        tick=jnp.int32(1500),
        fighters=s.fighters._replace(pos=s.fighters.pos.at[2].set(jnp.array([13.0, 0.0, 0.0]))),
    )
    hp_pre = float(s_ot.fighters.hp[2])
    s_ot, _, _, _ = step(s_ot, _act(), cfg)
    assert bool(s_ot.objectives.storm_active)
    assert float(s_ot.objectives.storm_radius) < 11.0
    assert float(s_ot.fighters.hp[2]) < hp_pre


def test_aim_mask_collapses_when_cannot_turn():
    cfg = default_config()
    s = reset(jax.random.PRNGKey(9), make_element_masks_1v1(0x01, 0x02), config=cfg)
    mask0 = get_action_mask(s)
    assert int(jnp.sum(mask0.aim[0])) == 33
    assert int(jnp.sum(mask0.aim[1])) == 1  # inactive slot

    # Stunned or casting fighter cannot turn -> aim collapses to single bin (0) to eliminate dummy entropy
    s_blocked = s._replace(
        fighters=s.fighters._replace(
            stunned_ticks=s.fighters.stunned_ticks.at[0].set(5),
            cast_ability=s.fighters.cast_ability.at[2].set(jnp.uint8(6)),
        )
    )
    mask1 = get_action_mask(s_blocked)
    assert int(jnp.sum(mask1.aim[0])) == 1 and bool(mask1.aim[0, 16])
    assert int(jnp.sum(mask1.aim[2])) == 1 and bool(mask1.aim[2, 16])


def test_step_record_events_false_bit_exact_parity():
    cfg = default_config()
    s_rec = reset(
        jax.random.PRNGKey(17),
        make_element_masks_2v2(0x03, 0x05, 0x0A, 0x0C),
        active_mask=jnp.array([True, True, True, True], dtype=jnp.bool_),
        config=cfg,
    )
    s_fast = s_rec
    key = jax.random.PRNGKey(99)
    for t in range(40):
        key, k_m, k_a, k_v, k_r = jax.random.split(key, 5)
        act = Action(
            move=jax.random.randint(k_m, (4,), 0, 9),
            aim=jax.random.randint(k_a, (4,), 0, 33),
            verb=jax.random.randint(k_v, (4,), 0, 10),
            range_tier=jax.random.randint(k_r, (4,), 0, 3),
        )
        s_rec, r_rec, d_rec, _ = step(s_rec, act, cfg, record_events=True)
        s_fast, r_fast, d_fast, info_fast = step(s_fast, act, cfg, record_events=False)
        assert bool(jnp.array_equal(r_rec, r_fast)), f"Reward mismatch at tick {t}"
        assert bool(jnp.array_equal(d_rec, d_fast)), f"Done mismatch at tick {t}"
        assert not bool(jnp.any(info_fast.events.valid)), "record_events=False must emit no events"
        for a, b in zip(jax.tree.leaves(s_rec), jax.tree.leaves(s_fast)):
            assert bool(jnp.array_equal(a, b)), f"State leaf mismatch at tick {t}"


def test_burn_dot_and_zone_damage_credit_attacker():
    cfg = default_config()
    s = reset(jax.random.PRNGKey(21), make_element_masks_1v1(0x01, 0x02), config=cfg)

    # 1. Burn DoT attributed via ignited_src gives positive shaping credit to attacker (slot 0)
    s_burn = s._replace(
        fighters=s.fighters._replace(
            ignited_ticks=s.fighters.ignited_ticks.at[2].set(jnp.int16(20)),
            ignited_dps=s.fighters.ignited_dps.at[2].set(jnp.float32(10.0)),
            ignited_src=s.fighters.ignited_src.at[2].set(jnp.int8(0)),
        )
    )
    hp2_pre = float(s_burn.fighters.hp[2])
    s_burn_next, r_burn, _, info_burn = step(s_burn, _act(), cfg, record_events=False)
    dmg_burn = hp2_pre - float(s_burn_next.fighters.hp[2])
    assert dmg_burn > 0.0
    assert float(info_burn.damage_dealt[0]) > 0.0
    assert np.isclose(float(info_burn.damage_dealt[0]), dmg_burn, atol=1e-5)
    assert float(r_burn[0]) > 0.0

    # 2. Fire trail zone attributes both zone_dot and ignited_src to zone owner (slot 0)
    zones = spawn_zone(
        s.zones,
        jnp.bool_(True),
        s.fighters.pos[2],
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.float32(2.0),
        jnp.float32(2.0),
        jnp.uint8(ZONE_FIRE_TRAIL),
        jnp.uint8(ELEM_FIRE),
        jnp.int8(0),
        jnp.int8(0),
        jnp.int16(20),
        jnp.float32(1.0),
    )
    s_zone = s._replace(zones=zones)
    hp2_zone_pre = float(s_zone.fighters.hp[2])
    s_zone_next, r_zone, _, info_zone = step(s_zone, _act(), cfg, record_events=False)
    dmg_zone = hp2_zone_pre - float(s_zone_next.fighters.hp[2])
    assert dmg_zone > 0.0
    assert int(s_zone_next.fighters.ignited_src[2]) == 0
    assert np.isclose(float(info_zone.damage_dealt[0]), dmg_zone, atol=1e-5)
    assert float(r_zone[0]) > 0.0


def _combat_state(m0, m2, positions, *, team_game=False):
    active = jnp.array([True, team_game, True, team_game])
    state = reset(jax.random.PRNGKey(101), make_element_masks_2v2(m0, 4, m2, 1), active)
    return state._replace(fighters=state.fighters._replace(pos=jnp.asarray(positions, dtype=jnp.float32)))


def _cast(state, verb, ticks, tier=1, aim=16):
    for tick in range(ticks):
        action = _act(v0=verb, t0=tier, a0=aim) if tick == 0 else _act()
        state, reward, _, info = step(state, action)
    return state, reward, info


def _shot(state, pos, vel, *, owner=0, ability=VERB_FIRE_1, element=ELEM_FIRE, damage=16, flags=0):
    return state._replace(projectiles=spawn_projectile(
        state.projectiles, True, jnp.asarray(pos, dtype=jnp.float32), jnp.asarray(vel, dtype=jnp.float32),
        0.3, owner, state.fighters.team[owner], element, ability, damage, 0.0, 15, flags,
    ))


def test_macro_feint_allows_next_decision_and_guard_latches_initial_facing():
    from kinetix.rl.rollout import step_macro

    cfg = default_config()
    state = reset(jax.random.PRNGKey(4), make_element_masks_1v1(1, 2))
    state, *_ = step_macro(state, _act(v0=VERB_FIRE_3), cfg)
    assert int(state.fighters.cast_timer[0]) == 2
    state, *_ = step_macro(state, _act(v0=VERB_GUARD_OR_CANCEL), cfg)
    assert int(state.fighters.cast_ability[0]) == 0
    assert bool(get_action_mask(state).verb[0, VERB_GUARD_OR_CANCEL])
    state, *_ = step_macro(state, _act(v0=VERB_GUARD_OR_CANCEL, a0=28), cfg)
    assert float(state.fighters.aim[0]) == pytest.approx(np.deg2rad(70))
    assert int(state.fighters.guard_ticks[0]) == 7
    assert np.flatnonzero(get_action_mask(state).aim[0]).tolist() == [16]
    state, *_ = step_macro(state, _act(a0=0), cfg)
    assert float(state.fighters.aim[0]) == pytest.approx(np.deg2rad(70))


@pytest.mark.parametrize('mask,aim,expected_hp,refund', [
    (2, 28, 64.0, 12), (2, 29, 64.0, 12), (2, 3, 64.0, 12),
    (2, 30, 40.0, 0), (4, 28, 60.0, 12),
    (8, 28, 59.5, 12), (15, 0, 60 + 5 * (0.65 + 0.35 / 4) - 0.5, 12),
])
def test_guard_arc_and_once_per_activation_bonuses(mask, aim, expected_hp, refund):
    state = _combat_state(1, mask, [[-4, 0, 0], [0, 6, 0], [0, 0, 0], [0, -6, 0]])
    f = state.fighters
    state = state._replace(fighters=f._replace(hp=f.hp.at[2].set(60.0)))
    shot = dict(pos=[-1, 0, 0.9], vel=[20, 0, 0], damage=10)
    state = _shot(_shot(state, **shot), **shot)
    state, *_ = step(state, _act(v2=VERB_GUARD_OR_CANCEL, a2=aim))
    assert float(state.fighters.hp[2]) == pytest.approx(expected_hp)
    assert float(state.fighters.energy[2]) == pytest.approx(50 + 0.6 - 4 + refund)
    assert int(state.fighters.cooldowns[2, VERB_GUARD_OR_CANCEL]) == 28
    assert int(state.fighters.guard_ticks[2]) == 8
    assert int(jnp.sum((state.projectiles.flags & PROJ_FLAG_REFLECTED) != 0)) == int(mask in (8, 15))


@pytest.mark.parametrize('mode', ['whiff', 'block', 'iframe', 'reflect', 'two_exposed', 'block_then_hit'])
def test_tidal_surge_heal_requires_first_exposed_enemy(mode):
    state = _combat_state(2, 8 if mode == 'reflect' else 4,
                          [[-4, 0, 0], [-4, 3, 0], [0, 0, 0], [2.5, 0, 0]], team_game=True)
    f = state.fighters
    if mode not in ('two_exposed', 'block_then_hit'):
        f = f._replace(pos=f.pos.at[3, 1].set(6))
    hp = f.hp.at[:2].set(50).at[2].set(60)
    state = state._replace(fighters=f._replace(hp=hp, empowered_ticks=f.empowered_ticks.at[0].set(20)))
    state, _, _ = _cast(state, VERB_WATER_2, 4, aim=0 if mode == 'whiff' else 16)
    np.testing.assert_array_equal(state.fighters.hp[:2], [50, 50])
    stored_damage = float(state.projectiles.damage[0])
    assert stored_damage > 13
    if mode == 'iframe':
        f = state.fighters
        state = state._replace(fighters=f._replace(iframe_ticks=f.iframe_ticks.at[2].set(20)))
    for tick in range(14):
        shield = tick == 0 and mode in ('block', 'reflect', 'block_then_hit')
        state, *_ = step(state, _act(v2=VERB_GUARD_OR_CANCEL if shield else VERB_IDLE))
    hit = mode in ('two_exposed', 'block_then_hit')
    expected_heal = 8 / 13 * stored_damage if hit else 0.0
    assert float(state.fighters.hp[1]) == pytest.approx(50 + expected_heal)
    # A reflected wave returns along the cast line and can damage its original caster.
    if mode == 'reflect':
        assert int(state.projectiles.flags[0]) & PROJ_FLAG_REFLECTED
        assert float(state.fighters.hp[0]) == pytest.approx(50 - stored_damage)
        assert float(state.fighters.hp[2]) == 60.0
    else:
        assert float(state.fighters.hp[0]) == pytest.approx(50 + expected_heal)
    assert bool(int(state.projectiles.hit_bitmask[0]) & 16) == hit
    if hit:
        assert int(state.projectiles.hit_bitmask[0]) & 12 == 12
        assert float(state.fighters.hp[3]) == pytest.approx(100 - stored_damage)


@pytest.mark.parametrize('verb,owner,passes', [
    (VERB_PRIMARY, 0, True), (VERB_EARTH_1, 0, True), (VERB_FIRE_1, 0, False),
    (VERB_PRIMARY, 1, False), (VERB_EARTH_1, 2, False),
])
def test_earth_pillar_passage_and_blind_cast_share_owner_rule(verb, owner, passes):
    cfg = default_config()._replace(reward_blind_cast_penalty=jnp.float32(0.2))
    state = _combat_state(5, 2, [[0, 0, 0], [-4, 5, 0], [7, 0, 0], [9, 5, 0]], team_game=True)
    state = state._replace(pillars=spawn_dynamic_pillar(state.pillars, True, jnp.array([2, 0]), owner, state.fighters.team[owner]))
    action = _act(v0=verb)
    for tick in range(3 if verb != VERB_PRIMARY else 2):
        state, reward, _, _ = step(state, action if tick == 0 else _act(), cfg)
    assert not bool(state.fighters.los_mask[0, 2]) or (owner == 0 and verb == VERB_FIRE_1)
    assert float(reward[0]) == pytest.approx(0.0 if passes else -0.2)
    assert bool(state.projectiles.active[0]) == passes
    if passes:
        assert float(state.pillars.hp[4]) == 45.0
        for _ in range(8):
            state, *_ = step(state, _act(), cfg)
        assert float(state.fighters.hp[2]) < 100.0


@pytest.mark.parametrize('finisher', [VERB_FIRE_1, VERB_WATER_1])
def test_pillar_aggregates_simultaneous_contacts_and_credits_one_break(finisher):
    from kinetix.sim.config import EVENT_PILLAR_BREAK

    state = reset(jax.random.PRNGKey(42), make_element_masks_1v1(4, 3))
    state = state._replace(pillars=spawn_dynamic_pillar(state.pillars, True, jnp.zeros(2), 0, 0))
    shot = dict(pos=[1.5, 0, 0.85], vel=[-20, 0, 0], owner=2, damage=16)
    state, _, _, info = step(_shot(state, **shot), _act())
    assert float(state.pillars.hp[4]) == 29.0
    assert bool(state.pillars.active[4]) and not _has_reaction(info, REACTION_MAGMA_FRACTURE)
    state = _shot(state, **shot, ability=VERB_WATER_1, element=ELEM_WATER)
    state = _shot(state, **shot, ability=finisher, element=ELEM_FIRE if finisher == VERB_FIRE_1 else ELEM_WATER)
    state, _, _, info = step(state, _act())
    assert not bool(state.pillars.active[4])
    breaks = np.asarray(info.events.valid & (info.events.event_type == EVENT_PILLAR_BREAK))
    assert np.asarray(info.events.src)[breaks].tolist() == [2]
    assert int(jnp.sum(info.reactions_triggered)) == int(finisher == VERB_FIRE_1)
    assert int(jnp.sum(state.zones.active & (state.zones.kind == ZONE_MOLTEN))) == int(finisher == VERB_FIRE_1)


@pytest.mark.parametrize('tier,wall_x,victim_x,spawns,hits', [
    (1, 2.0, 6.5, False, False), (1, 5.3, 6.7, True, False),
    (1, 8.0, 6.0, True, True), (0, 4.0, 2.0, True, True),
])
def test_inferno_checks_cover_at_release_and_detonation(tier, wall_x, victim_x, spawns, hits):
    from kinetix.sim.config import ZONE_INFERNO_TELEGRAPH

    state = _combat_state(1, 2, [[0, 0, 0], [0, 8, 0], [victim_x, 0, 0], [0, -8, 0]])
    state = state._replace(pillars=spawn_dynamic_pillar(state.pillars, True, jnp.array([wall_x, 0]), 2, 1))
    state, _, _ = _cast(state, VERB_FIRE_3, 7, tier=tier)
    assert bool(jnp.any(state.zones.active & (state.zones.kind == ZONE_INFERNO_TELEGRAPH))) == spawns
    assert int(state.fighters.cooldowns[0, VERB_FIRE_3]) == 104
    assert float(state.fighters.energy[0]) == pytest.approx(50 + 7 * 0.6 - 30)
    for _ in range(9):
        state, *_ = step(state, _act())
    assert (float(state.fighters.hp[2]) < 100) == hits


@pytest.mark.parametrize('verb,mask,distance,ticks,damage', [
    (VERB_EARTH_3, 4, 4.7, 4, 20), (VERB_FIRE_2, 1, 4.9, 3, 22),
    (VERB_WATER_3, 2, 7.1, 4, 8), (VERB_WATER_3, 2, 7.3, 4, 0),
    (VERB_AIR_3, 8, 5.0, 3, 12),
])
def test_area_release_timing_range_and_damage(verb, mask, distance, ticks, damage):
    state = _combat_state(mask, 1, [[0, 0, 0], [0, 8, 0], [distance, 0, 0], [0, -8, 0]])
    state, _, _ = _cast(state, verb, ticks - 1)
    assert int(state.fighters.cast_ability[0]) == verb and float(state.fighters.hp[2]) == 100.0
    state, _, _, info = step(state, _act())
    # Fire sweep also applies one tick of ignite on release.
    burn = 4.5 * 0.05 if verb == VERB_FIRE_2 else 0
    assert float(info.damage_dealt[0]) == pytest.approx(damage + burn)
    assert float(state.fighters.hp[2]) == pytest.approx(100 - damage - burn)
    if verb == VERB_WATER_3:
        assert float(state.fighters.vel[2, 2]) == 0
        assert bool(state.fighters.wet_ticks[2] > 0) == bool(damage)
        state, *_ = step(state, _act())
        assert float(state.fighters.hp[2]) == pytest.approx(100 - damage)


@pytest.mark.parametrize('verb,startup,speed,ttl', [(VERB_PRIMARY, 2, 19, 12), (VERB_EARTH_1, 3, 22, 18)])
def test_earth_projectile_release_and_recovery(verb, startup, speed, ttl):
    state = reset(jax.random.PRNGKey(101), make_element_masks_1v1(4, 1))
    state, _, _ = _cast(state, verb, startup - 1)
    assert not bool(jnp.any(state.projectiles.active))
    state, *_ = step(state, _act())
    assert bool(state.projectiles.active[0])
    assert int(state.fighters.recovery_ticks[0]) == 3
    assert float(state.projectiles.vel[0, 0]) == pytest.approx(speed)
    assert int(state.projectiles.ttl[0]) == ttl - 1


def test_vortex_holds_an_enemy_walking_outward():
    state = _combat_state(8, 1, [[-4, 0, 0], [-4, 5, 0], [2, 0, 0], [2, 5, 0]])
    state, _, _ = _cast(state, VERB_AIR_2, 4)
    start_x = float(state.fighters.pos[2, 0])
    for _ in range(12):
        state, *_ = step(state, _act(m2=1))
    assert 0.0 < float(state.fighters.pos[2, 0]) < start_x
    assert float(state.fighters.hp[2]) == 100.0


def test_fire_guard_pulses_once_across_ticks():
    state = _combat_state(1, 1, [[-2, 0, 0], [-4, 5, 0], [0, 0, 0], [2, 5, 0]])
    for tick in range(2):
        state = _shot(state, [-1, 0, 0.9], [20, 0, 0], damage=10)
        state, _, _, info = step(state, _act(v2=VERB_GUARD_OR_CANCEL if tick == 0 else VERB_IDLE))
        burn = 4.5 * 0.05
        assert float(info.damage_dealt[2]) == pytest.approx(burn + (6 if tick == 0 else 0))
        assert float(state.fighters.hp[2]) == pytest.approx(100 - (tick + 1) * 0.5)


@pytest.mark.parametrize('pillar_y,clear', [(2.7, False), (3.8, True)])
def test_inferno_sloping_ray_checks_entire_pillar_height(pillar_y, clear):
    from kinetix.sim.config import ZONE_INFERNO_TELEGRAPH

    state = _combat_state(1, 2, [[0, 8.5, 1.2], [-4, 5, 0], [0, -3, 0], [2, -5, 0]])
    state = state._replace(pillars=spawn_dynamic_pillar(state.pillars, True, jnp.array([0.0, pillar_y]), 2, 1))
    state, _, _ = _cast(state, VERB_FIRE_3, 7, tier=2)
    assert bool(jnp.any(state.zones.active & (state.zones.kind == ZONE_INFERNO_TELEGRAPH))) == clear


def test_storm_penalty_only_charges_exposed_fighter_for_remaining_hp():
    cfg = default_config()._replace(storm_start_tick=0, storm_start_radius=5.0, storm_end_radius=5.0,
                                    reward_win_bonus=0.0, reward_ko_bonus=0.0)
    state = _combat_state(1, 2, [[-8, 0, 0], [0, 5, 0], [1, 0, 0], [2, -5, 0]])
    state = state._replace(fighters=state.fighters._replace(hp=state.fighters.hp.at[0].set(0.05)))
    result, reward, done, _ = step(state, _act(), cfg)
    assert bool(done) and not bool(result.fighters.alive[0])
    np.testing.assert_allclose(reward, [-0.5 * 0.05 / 100.0, 0.0, 0.0, 0.0], atol=1e-8)


@pytest.mark.parametrize('owners', [(2, 0), (0, 2)])
def test_friendly_fireball_owns_nonlethal_melt(owners):
    from kinetix.sim.config import EVENT_PILLAR_BREAK

    state = reset(jax.random.PRNGKey(114), make_element_masks_1v1(5, 1))
    state = state._replace(pillars=spawn_dynamic_pillar(state.pillars, True, jnp.zeros(2), 0, 0))
    for owner in owners:
        state = _shot(state, [1.5, 0, 0.85], [-20, 0, 0], owner=owner)
    state, _, _, info = step(state, _act())
    molten = state.zones.active & (state.zones.kind == ZONE_MOLTEN)
    breaks = info.events.valid & (info.events.event_type == EVENT_PILLAR_BREAK)
    assert np.asarray(state.zones.owner_id)[np.asarray(molten)].tolist() == [0]
    assert np.asarray(info.events.src)[np.asarray(breaks)].tolist() == [0]
    np.testing.assert_array_equal(info.reactions_triggered, [1, 0, 0, 0])


@pytest.mark.parametrize('ally_distance,ally_hp,expected', [(4.49, 60, 68), (4.51, 60, 60), (1.5, 0, 0)])
def test_tidal_surge_heals_only_nearby_living_allies(ally_distance, ally_hp, expected):
    state = _combat_state(2, 1, [[-4, 0, 0], [-4, ally_distance, 0], [0, 0, 0], [8, 5, 0]], team_game=True)
    f = state.fighters
    state = state._replace(fighters=f._replace(hp=f.hp.at[0].set(97).at[1].set(ally_hp), alive=f.alive.at[1].set(ally_hp > 0)))
    state, _, _ = _cast(state, VERB_WATER_2, 10)
    assert float(state.fighters.hp[2]) == pytest.approx(87.0)
    assert float(state.fighters.hp[0]) == 100.0
    assert float(state.fighters.hp[1]) == pytest.approx(expected)


@pytest.mark.parametrize('shooter', [0, 2])
@pytest.mark.parametrize('swap_defenders', [False, True])
@pytest.mark.parametrize('guard_first', [True, False])
def test_piercing_wave_resolves_contacts_in_flight_order(shooter, swap_defenders, guard_first):
    from kinetix.sim.config import PROJ_FLAG_PIERCING

    defense = 2 - shooter
    shield = defense + int(swap_defenders)
    exposed = defense + int(not swap_defenders)
    direction = 1 if shooter == 0 else -1
    near, far = 1.70 * direction, 1.95 * direction
    masks = [2] * 4
    masks[shield] = 8
    state = reset(jax.random.PRNGKey(44), make_element_masks_2v2(*masks), jnp.ones(4, dtype=jnp.bool_))
    f = state.fighters
    pos = f.pos.at[shooter].set(jnp.array([-4 * direction, 0, 0])).at[shooter + 1].set(jnp.array([-4 * direction, 3, 0]))
    pos = pos.at[shield].set(jnp.array([near if guard_first else far, -0.65, 0]))
    pos = pos.at[exposed].set(jnp.array([far if guard_first else near, 0.65, 0]))
    f = f._replace(pos=pos, hp=f.hp.at[shooter:shooter + 2].set(50),
                   guard_ticks=f.guard_ticks.at[shield].set(8),
                   aim=f.aim.at[shield].set(np.pi if direction == 1 else 0))
    wave = spawn_projectile(state.projectiles, True, jnp.array([0, 0, 0.9]), jnp.array([14 * direction, 0, 0]),
                            1.15, shooter, f.team[shooter], ELEM_WATER, VERB_WATER_2, 13, 0, 12, PROJ_FLAG_PIERCING)
    state, *_ = step(state._replace(fighters=f, projectiles=wave), _act())
    assert int(state.projectiles.owner_id[0]) == shield
    assert int(state.projectiles.flags[0]) & PROJ_FLAG_REFLECTED
    assert float(state.fighters.hp[exposed]) == (100 if guard_first else 87)
    np.testing.assert_array_equal(state.fighters.hp[shooter:shooter + 2], 50 if guard_first else 58)
    impact_x = (near if guard_first else far) - direction * np.sqrt((1.15 + 0.55)**2 - 0.65**2)
    assert float(state.projectiles.pos[0, 0]) == pytest.approx(impact_x, abs=1e-5)
