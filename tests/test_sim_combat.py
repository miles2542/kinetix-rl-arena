"""Combat mechanics tests: 15 loadouts, core verbs, feint-cancel, 12 abilities, 6 reactions, modes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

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


def _act(v0=0, v2=0, m0=0, m2=0, a0=0, a2=32, t0=1, t2=1) -> Action:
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
    comp_expected = {1: (1.00, 100.0, 12.0), 2: (0.86, 100.0, 12.0), 3: (0.78, 100.0, 12.0), 4: (0.72, 100.0, 12.0)}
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
        assert float(core.dash_distance) >= 2.7 - 1e-5
        assert float(core.guard_block_frac) >= 0.70 - 1e-5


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
    s_parry, _, _, _ = step(s_parry, _act(v0=VERB_GUARD_OR_CANCEL, a0=0), cfg)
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
    assert int(state.fighters.recovery_ticks[0]) == 2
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
        state, _, _, _ = step(state, _act(v0=verb, a0=0, t0=1), cfg)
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

    # 2. MAGMA_FRACTURE (Fire projectile hitting dynamic Earthen Pillar -> melts into MOLTEN zone)
    s = reset(jax.random.PRNGKey(2), make_element_masks_1v1(0x01, 0x04), config=cfg)
    s = s._replace(
        pillars=spawn_dynamic_pillar(s.pillars, jnp.bool_(True), jnp.array([0.0, 0.0]), jnp.int8(2), jnp.int8(1)),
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
    assert int(jnp.sum(mask0.aim[0])) == 64
    assert int(jnp.sum(mask0.aim[1])) == 1  # inactive slot

    # Stunned or casting fighter cannot turn -> aim collapses to single bin (0) to eliminate dummy entropy
    s_blocked = s._replace(
        fighters=s.fighters._replace(
            stunned_ticks=s.fighters.stunned_ticks.at[0].set(5),
            cast_ability=s.fighters.cast_ability.at[2].set(jnp.uint8(6)),
        )
    )
    mask1 = get_action_mask(s_blocked)
    assert int(jnp.sum(mask1.aim[0])) == 1 and bool(mask1.aim[0, 0])
    assert int(jnp.sum(mask1.aim[2])) == 1 and bool(mask1.aim[2, 0])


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
            aim=jax.random.randint(k_a, (4,), 0, 64),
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
