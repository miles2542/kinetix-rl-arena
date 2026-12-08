"""Physics, determinism, swept anti-tunneling, 3D LoS, FoW ghost, and JAX vmap/scan tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from kinetix.sim import (
    Action,
    ELEM_FIRE,
    build_actor_observation,
    build_critic_state,
    clamp_to_octagon,
    default_config,
    get_action_mask,
    ground_height_at,
    make_element_masks_1v1,
    make_element_masks_2v2,
    reset,
    step,
)
from kinetix.sim.arena import OCT_APOTHEM, is_outside_octagon
from kinetix.sim.config import FIGHTER_RADIUS, PROJ_FLAG_PIERCING, VERB_FIRE_1, VERB_IDLE, ZONE_STEAM
from kinetix.sim.physics import compute_los_matrix, swept_segment_circle_hit
from kinetix.sim.reactions import spawn_dynamic_pillar, spawn_projectile, spawn_zone


def _idle_action() -> Action:
    return Action(
        move=jnp.zeros((4,), dtype=jnp.int32),
        aim=jnp.zeros((4,), dtype=jnp.int32),
        verb=jnp.zeros((4,), dtype=jnp.int32),
        range_tier=jnp.zeros((4,), dtype=jnp.int32),
    )


def test_determinism_identical_runs():
    cfg = default_config()
    masks = make_element_masks_1v1(0x05, 0x0A)
    s1 = reset(jax.random.PRNGKey(123), masks, config=cfg)
    s2 = reset(jax.random.PRNGKey(123), masks, config=cfg)

    act = Action(
        move=jnp.array([1, 0, 5, 0], dtype=jnp.int32),
        aim=jnp.array([0, 0, 32, 0], dtype=jnp.int32),
        verb=jnp.array([VERB_FIRE_1, 0, 7, 0], dtype=jnp.int32),
        range_tier=jnp.zeros((4,), dtype=jnp.int32),
    )
    for _ in range(15):
        s1, r1, d1, _ = step(s1, act, cfg)
        s2, r2, d2, _ = step(s2, act, cfg)
        assert np.allclose(r1, r2)
        assert bool(d1) == bool(d2)
    for a, b in zip(jax.tree.leaves(s1), jax.tree.leaves(s2)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_octagon_clamp_and_plinth_elevation():
    pts = jnp.array([[25.0, 0.0], [20.0, 20.0], [-18.0, 12.0], [0.0, -30.0]], dtype=jnp.float32)
    clamped = clamp_to_octagon(pts, margin=FIGHTER_RADIUS)
    assert not bool(jnp.any(is_outside_octagon(clamped, margin=FIGHTER_RADIUS - 1e-3)))
    assert float(jnp.max(jnp.linalg.norm(clamped, axis=-1))) <= OCT_APOTHEM + 1.5

    # Plinth top at (0, 8.5) has height 1.2m; center (0, 0) has height 0.0m; ramp midpoint ~0.6m
    h_top = float(ground_height_at(jnp.array([0.0, 8.5])))
    h_floor = float(ground_height_at(jnp.array([0.0, 0.0])))
    h_ramp = float(ground_height_at(jnp.array([0.0, 8.5 - 3.4])))
    assert abs(h_top - 1.2) < 1e-4
    assert abs(h_floor - 0.0) < 1e-4
    assert 0.5 < h_ramp < 0.7


def test_swept_segment_anti_tunneling_and_no_double_hit():
    # Direct unit test on swept_segment_circle_hit
    hit, t = swept_segment_circle_hit(
        jnp.array([0.0, 0.0]),
        jnp.array([10.0, 0.0]),
        jnp.array([5.0, 0.2]),
        jnp.float32(0.5),
    )
    assert bool(hit)
    assert 0.4 < float(t) < 0.5

    # Full sim anti-tunneling: projectile moving at 120 m/s (6m per tick!) crosses fighter at x=0
    cfg = default_config()
    masks = make_element_masks_1v1(0x01, 0x02)
    state = reset(jax.random.PRNGKey(0), masks, config=cfg)
    # Place slot 2 at (0, 0, 0)
    f = state.fighters._replace(
        pos=state.fighters.pos.at[2].set(jnp.array([0.0, 0.0, 0.0]))
    )
    # Spawn super-fast piercing projectile at (-3.0, 0, 0.9) moving +120 m/s (lands at +3.0 in 1 tick!)
    projs = spawn_projectile(
        state.projectiles,
        cond=jnp.bool_(True),
        pos=jnp.array([-3.0, 0.0, 0.9]),
        vel=jnp.array([120.0, 0.0, 0.0]),
        radius=jnp.float32(0.3),
        owner_id=jnp.int8(0),
        team=jnp.int8(0),
        element_id=jnp.uint8(ELEM_FIRE),
        ability_id=jnp.uint8(VERB_FIRE_1),
        damage=jnp.float32(20.0),
        knockback=jnp.float32(0.0),
        ttl=jnp.int16(5),
        flags=jnp.uint8(PROJ_FLAG_PIERCING),
    )
    state = state._replace(fighters=f, projectiles=projs)
    hp_before = float(state.fighters.hp[2])
    state, _, _, _ = step(state, _idle_action(), cfg)
    hp_after_1 = float(state.fighters.hp[2])
    assert hp_before - hp_after_1 == 20.0, "High-speed projectile must not tunnel!"
    assert int(state.projectiles.hit_bitmask[0]) & (1 << 2)

    # Slow piercing projectile overlapping target on tick 2 must NOT double-hit
    projs2 = state.projectiles._replace(
        pos=state.projectiles.pos.at[0].set(jnp.array([0.0, 0.0, 0.9])),
        vel=state.projectiles.vel.at[0].set(jnp.array([1.0, 0.0, 0.0])),
    )
    state = state._replace(projectiles=projs2)
    state, _, _, _ = step(state, _idle_action(), cfg)
    assert float(state.fighters.hp[2]) == hp_after_1, "hit_bitmask must prevent multi-tick double hits"


def test_3d_los_monolith_pillar_plinth_and_steam():
    cfg = default_config()
    masks = make_element_masks_1v1(0x04, 0x08)
    state = reset(jax.random.PRNGKey(1), masks, config=cfg)

    # 1. Clear LoS initially between (-10, 0) and (+10, 0)
    assert bool(state.fighters.los_mask[0, 2])

    # 2. Static monolith at (7.5, 5.5): place fighters on opposite sides -> blocked!
    f_mono = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([5.0, 5.5, 0.0])).at[2].set(jnp.array([10.0, 5.5, 0.0]))
    )
    los_mono = compute_los_matrix(f_mono, state.pillars, state.zones)
    assert not bool(los_mono[0, 2])

    # 3. Dynamic 1.0m Earthen Pillar at (0, 4.0):
    #    - On flat ground (0, 8.5, 0.0) vs (0, 0.0, 0.0) -> blocked!
    #    - From +1.2m plinth (0, 8.5, 1.2) vs (0, 0.0, 0.0) -> CLEAR LoS over the 1.0m pillar!
    pillars_dyn = spawn_dynamic_pillar(
        state.pillars, jnp.bool_(True), jnp.array([0.0, 4.0]), jnp.int8(0), jnp.int8(0)
    )
    f_flat = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([0.0, 7.0, 0.0])).at[2].set(jnp.array([0.0, 0.0, 0.0]))
    )
    los_flat = compute_los_matrix(f_flat, pillars_dyn, state.zones)
    assert not bool(los_flat[0, 2]), "1.0m Earthen Pillar must block flat-ground LoS"

    f_plinth = state.fighters._replace(
        pos=state.fighters.pos.at[0].set(jnp.array([0.0, 8.5, 1.2])).at[2].set(jnp.array([0.0, 0.0, 0.0]))
    )
    los_plinth = compute_los_matrix(f_plinth, pillars_dyn, state.zones)
    assert bool(los_plinth[0, 2]), "Standing on +1.2m plinth must see clearly over 1.0m Earthen Pillar"

    # 4. Dense STEAM zone (h=2.4m) at (0, 0) blocks flat-floor LoS (z_eye=1.3m <= 2.4m)
    zones_steam = spawn_zone(
        state.zones,
        cond=jnp.bool_(True),
        pos=jnp.array([0.0, 0.0, 0.0]),
        vel=jnp.zeros((2,)),
        radius=jnp.float32(2.8),
        height=jnp.float32(2.4),
        kind=jnp.uint8(ZONE_STEAM),
        element_id=jnp.uint8(1),
        owner_id=jnp.int8(0),
        owner_team=jnp.int8(0),
        ttl=jnp.int16(30),
        power=jnp.float32(1.0),
    )
    los_steam = compute_los_matrix(state.fighters, state.pillars, zones_steam)
    assert not bool(los_steam[0, 2]), "Dense STEAM zone must block LoS"

    # 5. Actor obs masks hidden enemy & decays ghost; Critic state stays unmasked
    state_hidden = state._replace(zones=zones_steam)
    state_hidden, _, _, _ = step(state_hidden, _idle_action(), cfg)
    obs = build_actor_observation(state_hidden, cfg)
    critic = build_critic_state(state_hidden, cfg)
    assert obs.self_features.shape == (4, 48)
    assert obs.fighter_tokens.shape == (4, 4, 24)
    assert critic.fighter_tokens.shape == (4, 32)
    # Visibility flag (index 20 in fighter_tokens) is 0 for enemy 2 from observer 0
    assert float(obs.fighter_tokens[0, 2, 20]) == 0.0
    assert int(state_hidden.fighters.last_seen_age[0, 2]) == 1


def test_1v1_and_2v2_static_shape_parity():
    cfg = default_config()
    s1 = reset(jax.random.PRNGKey(0), make_element_masks_1v1(0x01, 0x02), config=cfg)
    s2 = reset(
        jax.random.PRNGKey(0),
        make_element_masks_2v2(0x01, 0x04, 0x02, 0x08),
        active_mask=jnp.array([True, True, True, True]),
        config=cfg,
    )
    for a, b in zip(jax.tree.leaves(s1), jax.tree.leaves(s2)):
        assert a.shape == b.shape and a.dtype == b.dtype


def test_vmap_scan_zero_nan_stress():
    cfg = default_config()
    num_envs = 64
    num_steps = 80
    keys = jax.random.split(jax.random.PRNGKey(99), num_envs)
    masks = jnp.broadcast_to(make_element_masks_1v1(0x05, 0x0F), (num_envs, 4, 4))

    init_states = jax.vmap(lambda k, m: reset(k, m, config=cfg))(keys, masks)

    def rollout_one(state, step_keys):
        def body(st, k):
            amask = get_action_mask(st)
            k1, k2, k3, k4 = jax.random.split(k, 4)
            move = jax.random.randint(k1, (4,), 0, 9)
            aim = jax.random.randint(k2, (4,), 0, 64)
            # Sample valid verbs using logits masked by -1e9
            logits = jnp.where(amask.verb, 0.0, -1e9)
            verb = jax.random.categorical(k3, logits, axis=-1)
            tier = jax.random.randint(k4, (4,), 0, 4)
            act = Action(move=move, aim=aim, verb=verb, range_tier=tier)
            nst, rew, done, _ = step(st, act, cfg)
            return nst, (rew, done)

        return jax.lax.scan(body, state, step_keys)

    step_keys = jax.random.split(jax.random.PRNGKey(7), num_envs * num_steps).reshape(
        (num_envs, num_steps, 2)
    )
    final_states, (rews, _dones) = jax.jit(jax.vmap(rollout_one))(init_states, step_keys)

    assert not bool(jnp.any(jnp.isnan(rews)))
    for leaf in jax.tree.leaves(final_states):
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            assert not bool(jnp.any(jnp.isnan(leaf))), "NaN detected in EnvState!"
            assert not bool(jnp.any(jnp.isinf(leaf))), "Inf detected in EnvState!"


def test_review_regressions_walk_speed_multiproc_plinth_aim_and_post_done():
    cfg = default_config()

    # 1. Continuous walking converges to <= BASE_MOVE_SPEED (5.5 m/s) and never self-stuns on monolith
    s = reset(jax.random.PRNGKey(10), make_element_masks_1v1(0x01, 0x02), config=cfg)
    s = s._replace(fighters=s.fighters._replace(pos=s.fighters.pos.at[0].set(jnp.array([4.0, 5.5, 0.0]))))
    walk_right = Action(
        move=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        aim=jnp.zeros((4,), dtype=jnp.int32),
        verb=jnp.zeros((4,), dtype=jnp.int32),
        range_tier=jnp.zeros((4,), dtype=jnp.int32),
    )
    for _ in range(20):
        s, _, _, _ = step(s, walk_right, cfg)
        assert float(jnp.linalg.norm(s.fighters.vel[0, :2])) <= 5.6
        assert int(s.fighters.stunned_ticks[0]) == 0
        assert float(s.fighters.hp[0]) == 100.0

    # 2. Two simultaneous projectiles hitting same fighter in 1 tick both deal damage
    s2 = reset(jax.random.PRNGKey(11), make_element_masks_1v1(0x01, 0x02), config=cfg)
    s2 = s2._replace(fighters=s2.fighters._replace(pos=s2.fighters.pos.at[2].set(jnp.array([0.0, 0.0, 0.0]))))
    p = spawn_projectile(
        s2.projectiles, jnp.bool_(True), jnp.array([-1.0, 0.0, 0.9]), jnp.array([30.0, 0.0, 0.0]),
        jnp.float32(0.35), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_FIRE_1),
        jnp.float32(15.0), jnp.float32(0.0), jnp.int16(5), jnp.uint8(0),
    )
    p = spawn_projectile(
        p, jnp.bool_(True), jnp.array([-1.2, 0.0, 0.9]), jnp.array([35.0, 0.0, 0.0]),
        jnp.float32(0.35), jnp.int8(0), jnp.int8(0), jnp.uint8(ELEM_FIRE), jnp.uint8(VERB_FIRE_1),
        jnp.float32(12.0), jnp.float32(0.0), jnp.int16(5), jnp.uint8(0),
    )
    s2 = s2._replace(projectiles=p)
    s2, _, _, _ = step(s2, _idle_action(), cfg)
    assert abs(float(s2.fighters.hp[2]) - (100.0 - 27.0)) < 1e-3, "Both simultaneous projectiles must hit!"

    # 3. Plinth (+1.2m) shooter hitting grounded target with narrow WATER_1 needle
    s3 = reset(jax.random.PRNGKey(12), make_element_masks_1v1(0x02, 0x01), config=cfg)
    s3 = s3._replace(
        fighters=s3.fighters._replace(
            pos=s3.fighters.pos.at[0].set(jnp.array([0.0, 8.5, 1.2])).at[2].set(jnp.array([0.0, 2.5, 0.0])),
            energy=jnp.full((4,), 80.0),
        )
    )
    # Aim -Y is 270 deg = sector 48
    fire_w1 = Action(
        move=jnp.zeros((4,), dtype=jnp.int32),
        aim=jnp.array([48, 0, 16, 0], dtype=jnp.int32),
        verb=jnp.array([7, 0, 0, 0], dtype=jnp.int32),
        range_tier=jnp.zeros((4,), dtype=jnp.int32),
    )
    s3, _, _, _ = step(s3, fire_w1, cfg)
    for _ in range(12):
        s3, _, _, _ = step(s3, _idle_action(), cfg)
    assert float(s3.fighters.hp[2]) < 95.0, "Plinth-to-floor WATER_1 shot must auto-pitch and hit!"

    # 4. Post-done steps emit zero valid events
    s_done = s3._replace(done=jnp.bool_(True))
    _, _, _, info_done = step(s_done, _idle_action(), cfg)
    assert not bool(jnp.any(info_done.events.valid))

