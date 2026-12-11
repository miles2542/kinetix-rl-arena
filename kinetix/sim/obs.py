"""Action masking, egocentric actor observations (LoS FoW + ghost), and privileged critic state."""

from __future__ import annotations

import math

import jax.numpy as jnp

from kinetix.sim.abilities import (
    FEINT_MIN_STARTUP_TICK,
    VERB_ENERGY_COST,
    VERB_IS_GROUND_TARGETED,
    VERB_REQUIRED_ELEM,
)
from kinetix.sim.arena import OCT_NORMALS, PLINTH_XY
from kinetix.sim.config import (
    MAX_ENERGY,
    MAX_FIGHTERS,
    MAX_TICKS,
    NUM_AIM,
    POLAR_AIM_CENTER_BIN,
    NUM_MOVE,
    NUM_RANGE_TIERS,
    NUM_VERBS,
    PROJ_FLAG_FIRESTORM,
    PROJ_FLAG_GUARD_CRACKER,
    PROJ_FLAG_PIERCING,
    PROJ_FLAG_REFLECTED,
    R_ARENA,
    SHRINE_POS,
    VERB_GUARD_OR_CANCEL,
    VERB_IDLE,
    EnvConfig,
)
from kinetix.sim.types import (
    ActionMask,
    ActorObservation,
    CriticState,
    EnvState,
    FighterState,
    ProjectileState,
)


def compute_reference_bearing(fighters: FighterState) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return the nearest enemy or ghost bearing, preferring visible enemies."""
    f = fighters
    enemy = (f.team[:, None] != f.team[None, :]) & (f.active & f.alive)[None, :]
    effective_pos = jnp.where(f.los_mask[:, :, None], f.pos[None, :, :], f.last_seen_pos)
    delta = effective_pos[:, :, :2] - f.pos[:, None, :2]
    d2 = jnp.sum(delta * delta, axis=-1)
    nearest = jnp.argmin(jnp.where(enemy, d2 + jnp.where(f.los_mask, 0.0, 1e3), jnp.inf), axis=-1)
    rows = jnp.arange(MAX_FIGHTERS)
    has_target = jnp.any(enemy, axis=-1)
    direction = delta[rows, nearest]
    valid_bearing = has_target & (d2[rows, nearest] > 1e-8)
    safe_direction = jnp.where(valid_bearing[:, None], direction, jnp.array([1.0, 0.0], dtype=jnp.float32))
    ref_ang = jnp.where(
        valid_bearing, jnp.arctan2(safe_direction[:, 1], safe_direction[:, 0]),
        jnp.mod(f.aim, 2.0 * math.pi),
    ).astype(jnp.float32)
    ref_dir = jnp.stack([jnp.cos(ref_ang), jnp.sin(ref_ang)], axis=-1)
    return ref_ang, has_target, ref_dir


def _projectile_extra_features(projectiles: ProjectileState) -> jnp.ndarray:
    flags = (projectiles.flags[:, None] & jnp.array(
        [PROJ_FLAG_PIERCING, PROJ_FLAG_GUARD_CRACKER, PROJ_FLAG_FIRESTORM, PROJ_FLAG_REFLECTED],
        dtype=jnp.uint8,
    )) != 0
    return jnp.concatenate([
        jnp.clip(projectiles.ttl.astype(jnp.float32) / 20.0, 0.0, 1.0)[:, None],
        flags.astype(jnp.float32),
    ], axis=-1)


def get_action_mask(state: EnvState) -> ActionMask:
    """Compute strict per-fighter boolean action masks for (move, aim, verb, range_tier)."""
    f = state.fighters
    can_act = f.active & f.alive & (f.stunned_ticks <= 0) & (~state.done)

    # Movement allowed unless inactive/dead/stunned/dashing/casting
    can_move = can_act & (f.dash_ticks <= 0) & (f.cast_ability == 0)
    move_mask = jnp.ones((MAX_FIGHTERS, NUM_MOVE), dtype=jnp.bool_)
    move_mask = jnp.where(
        can_move[:, None],
        move_mask,
        jnp.eye(1, NUM_MOVE, dtype=jnp.bool_),  # Only stop (0) allowed
    )

    can_turn = can_act & (f.cast_ability == 0) & (f.guard_ticks == 0)
    aim_mask = jnp.where(
        can_turn[:, None],
        jnp.ones((MAX_FIGHTERS, NUM_AIM), dtype=jnp.bool_),
        (jnp.arange(NUM_AIM) == POLAR_AIM_CENTER_BIN)[None, :],
    )

    # Verb availability
    is_casting = f.cast_ability != 0
    is_busy = (f.dash_ticks > 0) | (f.guard_ticks > 0) | (f.recovery_ticks > 0)
    can_start_new = can_act & (~is_casting) & (~is_busy)

    # Check element requirement for each verb 0..15: (4, 16)
    req_elem = VERB_REQUIRED_ELEM[None, :]  # (1, 16)
    safe_req = jnp.clip(req_elem, 0, 3)
    has_req_elem = (req_elem < 0) | jnp.take_along_axis(f.element_mask, safe_req, axis=-1)
    cd_ready = f.cooldowns <= 0
    energy_ready = f.energy[:, None] >= VERB_ENERGY_COST[None, :]

    new_verb_ok = can_start_new[:, None] & has_req_elem & cd_ready & energy_ready

    # Reactive FEINT_CANCEL: during startup ticks >= 2 and before release
    can_feint = (
        can_act
        & is_casting
        & (f.cast_timer >= FEINT_MIN_STARTUP_TICK)
        & (f.cast_timer < f.cast_startup)
    )

    verb_mask = new_verb_ok
    verb_mask = verb_mask.at[:, VERB_IDLE].set(True)
    verb_mask = verb_mask.at[:, VERB_GUARD_OR_CANCEL].set(
        verb_mask[:, VERB_GUARD_OR_CANCEL] | can_feint
    )

    # Range tier mask: all 4 tiers valid when any ground-targeted verb is valid, else only tier 0
    any_ground_verb = jnp.any(verb_mask & VERB_IS_GROUND_TARGETED[None, :], axis=-1)
    range_mask = jnp.where(
        any_ground_verb[:, None],
        jnp.ones((MAX_FIGHTERS, NUM_RANGE_TIERS), dtype=jnp.bool_),
        jnp.eye(1, NUM_RANGE_TIERS, dtype=jnp.bool_),
    )

    return ActionMask(
        move=move_mask,
        aim=aim_mask,
        verb=verb_mask,
        range_tier=range_mask,
    )


def build_actor_observation(state: EnvState, config: EnvConfig) -> ActorObservation:
    """Build entity-centric egocentric actor observations with LoS FoW and decaying ghost."""
    f = state.fighters
    inv_r = 1.0 / R_ARENA

    ref_ang, _, _ = compute_reference_bearing(f)
    plinth_delta = PLINTH_XY[None, :, :] - f.pos[:, None, :2]
    plinth_dist = jnp.sqrt(jnp.sum(plinth_delta * plinth_delta, axis=-1) + 1e-8)
    nearest_plinth = jnp.argmin(plinth_dist, axis=-1)
    wall_clearances = (config.arena_radius * math.cos(math.pi / 8.0) - f.pos[:, :2] @ OCT_NORMALS.T) * inv_r

    # Self features: float32[4, 63]
    # pos(3), vel(3), cos/sin aim(2), hp_frac(1), max_hp/150(1), power_scale(1), energy/100(1),
    # element_mask(4), cooldowns(16), cast_ability/15(1), cast_progress(1), recovery/10(1),
    # guard/8(1), dash/6(1), iframe/4(1), empowered/100(1), ignited/100(1), wet/100(1),
    # chilled/100(1), stunned/40(1), armored/40(1), active(1), alive(1), team(1), balance_mode(1)
    # reference bearing(2), wall clearances(8), nearest plinth(3), plinth height(1), arena radius(1)
    cast_prog = jnp.where(
        f.cast_startup > 0, f.cast_timer.astype(jnp.float32) / jnp.maximum(f.cast_startup, 1), 0.0
    )
    self_features = jnp.concatenate(
        [
            f.pos * inv_r,  # 3
            f.vel / 20.0,  # 3
            jnp.cos(f.aim)[:, None],  # 1
            jnp.sin(f.aim)[:, None],  # 1
            (f.hp / jnp.maximum(f.max_hp, 1.0))[:, None],  # 1
            (f.max_hp / 150.0)[:, None],  # 1
            f.power_scale[:, None],  # 1
            (f.energy / MAX_ENERGY)[:, None],  # 1
            f.element_mask.astype(jnp.float32),  # 4
            jnp.clip(f.cooldowns.astype(jnp.float32) / 120.0, 0.0, 1.0),  # 16
            (f.cast_ability.astype(jnp.float32) / 15.0)[:, None],  # 1
            cast_prog[:, None],  # 1
            jnp.clip(f.recovery_ticks.astype(jnp.float32) / 10.0, 0.0, 1.0)[:, None],  # 1
            (f.guard_ticks.astype(jnp.float32) / 8.0)[:, None],  # 1
            (f.dash_ticks.astype(jnp.float32) / 6.0)[:, None],  # 1
            (f.iframe_ticks.astype(jnp.float32) / 4.0)[:, None],  # 1
            jnp.clip(f.empowered_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.ignited_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.wet_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.chilled_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.stunned_ticks.astype(jnp.float32) / 40.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.armored_ticks.astype(jnp.float32) / 40.0, 0.0, 1.0)[:, None],  # 1
            f.active.astype(jnp.float32)[:, None],  # 1
            f.alive.astype(jnp.float32)[:, None],  # 1
            f.team.astype(jnp.float32)[:, None],  # 1
            jnp.full((MAX_FIGHTERS, 1), config.balance_mode.astype(jnp.float32)),  # 1
        ],
        axis=-1,
    )  # (4, 48)
    self_features = jnp.concatenate([
        self_features, jnp.cos(ref_ang)[:, None], jnp.sin(ref_ang)[:, None], wall_clearances,
        plinth_delta[jnp.arange(MAX_FIGHTERS), nearest_plinth] * inv_r,
        jnp.min(plinth_dist, axis=-1)[:, None] * inv_r,
        jnp.full((MAX_FIGHTERS, 1), config.plinth_height / 1.2),
        jnp.full((MAX_FIGHTERS, 1), config.arena_radius * inv_r),
    ], axis=-1)

    # Fighter tokens per observer i -> target j: float32[4, 4, 30]
    same_team = f.team[:, None] == f.team[None, :]  # (4, 4)
    is_visible = same_team | f.los_mask  # Allies always visible; enemies gated by LoS
    eff_pos = jnp.where(is_visible[:, :, None], f.pos[None, :, :], f.last_seen_pos)  # (4, 4, 3)
    rel_pos = (eff_pos - f.pos[:, None, :]) * inv_r  # (4, 4, 3)
    eff_vel = jnp.where(is_visible[:, :, None], f.vel[None, :, :] / 20.0, 0.0)  # (4, 4, 3)
    eff_aim_c = jnp.where(is_visible, jnp.cos(f.aim)[None, :], 0.0)
    eff_aim_s = jnp.where(is_visible, jnp.sin(f.aim)[None, :], 0.0)
    hp_frac = (f.hp / jnp.maximum(f.max_hp, 1.0))[None, :]
    eff_hp = jnp.where(is_visible, hp_frac, 0.0)
    eff_energy = jnp.where(is_visible, (f.energy / MAX_ENERGY)[None, :], 0.0)
    eff_cast = jnp.where(is_visible, (f.cast_ability.astype(jnp.float32) / 15.0)[None, :], 0.0)
    eff_cast_p = jnp.where(is_visible, cast_prog[None, :], 0.0)
    eff_guard = jnp.where(is_visible, (f.guard_ticks > 0).astype(jnp.float32)[None, :], 0.0)
    eff_ign = jnp.where(is_visible, (f.ignited_ticks > 0).astype(jnp.float32)[None, :], 0.0)
    eff_wet = jnp.where(is_visible, (f.wet_ticks > 0).astype(jnp.float32)[None, :], 0.0)
    eff_stun = jnp.where(is_visible, (f.stunned_ticks > 0).astype(jnp.float32)[None, :], 0.0)
    ghost_age = jnp.clip(f.last_seen_age.astype(jnp.float32) / 200.0, 0.0, 1.0)
    is_self = jnp.eye(MAX_FIGHTERS, dtype=jnp.float32)
    elem_b = jnp.broadcast_to(f.element_mask.astype(jnp.float32)[None, :, :], (4, 4, 4))

    fighter_tokens = jnp.concatenate(
        [
            rel_pos,  # 3
            eff_vel,  # 3
            eff_aim_c[:, :, None],  # 1
            eff_aim_s[:, :, None],  # 1
            eff_hp[:, :, None],  # 1
            eff_energy[:, :, None],  # 1
            elem_b,  # 4
            eff_cast[:, :, None],  # 1
            eff_cast_p[:, :, None],  # 1
            eff_guard[:, :, None],  # 1
            eff_ign[:, :, None],  # 1
            eff_wet[:, :, None],  # 1
            eff_stun[:, :, None],  # 1
            is_visible.astype(jnp.float32)[:, :, None],  # 1
            ghost_age[:, :, None],  # 1
            same_team.astype(jnp.float32)[:, :, None],  # 1
            is_self[:, :, None],  # 1
        ],
        axis=-1,
    )  # (4, 4, 24)
    fighter_extra = jnp.stack([
        f.recovery_ticks.astype(jnp.float32) / 10.0,
        f.dash_ticks.astype(jnp.float32) / 6.0,
        f.iframe_ticks.astype(jnp.float32) / 4.0,
        f.armored_ticks.astype(jnp.float32) / 40.0,
        f.chilled_ticks.astype(jnp.float32) / 100.0,
        f.power_scale,
    ], axis=-1)
    fighter_tokens = jnp.concatenate([fighter_tokens, jnp.where(is_visible[:, :, None], fighter_extra[None, :, :], 0.0)], axis=-1)
    fighter_mask = jnp.broadcast_to((f.active & f.alive)[None, :], (4, 4))

    # Projectile tokens: float32[4, 32, 19]
    p = state.projectiles
    p_rel = (p.pos[None, :, :] - f.pos[:, None, :]) * inv_r  # (4, 32, 3)
    p_vel = jnp.broadcast_to(p.vel[None, :, :] / 30.0, (4, 32, 3))  # (4, 32, 3)
    p_friendly = (p.team[None, :] == f.team[:, None]).astype(jnp.float32)  # (4, 32)
    p_elem_oh = jnp.eye(5, dtype=jnp.float32)[jnp.clip(p.element_id, 0, 4)]  # (32, 5)
    p_elem_b = jnp.broadcast_to(p_elem_oh[None, :, :], (4, 32, 5))
    p_rad = jnp.broadcast_to((p.radius / 2.0)[None, :, None], (4, 32, 1))
    p_dmg = jnp.broadcast_to((p.damage / 30.0)[None, :, None], (4, 32, 1))
    projectile_tokens = jnp.concatenate(
        [p_rel, p_vel, p_friendly[:, :, None], p_elem_b, p_rad, p_dmg, jnp.broadcast_to(_projectile_extra_features(p)[None, :, :], (4, 32, 5))], axis=-1
    )  # (4, 32, 19)
    projectile_mask = jnp.broadcast_to(p.active[None, :], (4, 32))

    # Zone tokens: float32[4, 16, 14]
    z = state.zones
    z_rel = (z.pos[None, :, :] - f.pos[:, None, :]) * inv_r  # (4, 16, 3)
    z_rad = jnp.broadcast_to((z.radius / 5.0)[None, :, None], (4, 16, 1))
    z_h = jnp.broadcast_to((z.height / 3.0)[None, :, None], (4, 16, 1))
    z_kind_oh = jnp.eye(8, dtype=jnp.float32)[jnp.clip(z.kind.astype(jnp.int32) - 1, 0, 7)]  # (16, 8)
    z_kind_b = jnp.broadcast_to(z_kind_oh[None, :, :], (4, 16, 8))
    z_friendly = (z.owner_team[None, :] == f.team[:, None]).astype(jnp.float32)[:, :, None]
    zone_tokens = jnp.concatenate([z_rel, z_rad, z_h, z_kind_b, z_friendly], axis=-1)  # (4, 16, 14)
    zone_mask = jnp.broadcast_to(z.active[None, :], (4, 16))

    # Pillar tokens: float32[4, 16, 10]
    pl = state.pillars
    pl_rel = (pl.pos[None, :, :] - f.pos[:, None, :]) * inv_r  # (4, 16, 3)
    pl_rad = jnp.broadcast_to((pl.radius / 2.0)[None, :, None], (4, 16, 1))
    pl_h = jnp.broadcast_to((pl.height / 3.5)[None, :, None], (4, 16, 1))
    pl_static = jnp.broadcast_to(pl.is_static.astype(jnp.float32)[None, :, None], (4, 16, 1))
    pl_hp = jnp.broadcast_to((pl.hp / jnp.maximum(pl.max_hp, 1.0))[None, :, None], (4, 16, 1))
    pl_ttl = jnp.broadcast_to((pl.ttl.astype(jnp.float32) / 160.0)[None, :, None], (4, 16, 1))
    pl_friendly = (pl.owner_team[None, :] == f.team[:, None]).astype(jnp.float32)[:, :, None]
    pl_active = jnp.broadcast_to(pl.active.astype(jnp.float32)[None, :, None], (4, 16, 1))
    pillar_tokens = jnp.concatenate(
        [pl_rel, pl_rad, pl_h, pl_static, pl_hp, pl_ttl, pl_friendly, pl_active], axis=-1
    )  # (4, 16, 10)
    pillar_mask = jnp.broadcast_to(pl.active[None, :], (4, 16))

    # Global features per fighter: float32[4, 12]
    obj = state.objectives
    shrine_xy = jnp.array(SHRINE_POS, dtype=jnp.float32)
    shrine_rel = (shrine_xy[None, :] - f.pos[:, :2]) * inv_r  # (4, 2)
    shrine_mine = (obj.shrine_team == f.team).astype(jnp.float32)[:, None]
    time_frac = jnp.full((4, 1), state.tick.astype(jnp.float32) / float(MAX_TICKS))
    global_features = jnp.concatenate(
        [
            time_frac,  # 1
            shrine_rel,  # 2
            jnp.full((4, 1), obj.shrine_active.astype(jnp.float32)),  # 1
            jnp.full((4, 1), obj.shrine_progress),  # 1
            shrine_mine,  # 1
            jnp.full((4, 1), obj.shrine_respawn_ticks.astype(jnp.float32) / 400.0),  # 1
            jnp.full((4, 1), obj.storm_active.astype(jnp.float32)),  # 1
            jnp.full((4, 1), obj.storm_radius * inv_r),  # 1
            jnp.full((4, 1), config.balance_mode.astype(jnp.float32)),  # 1
            f.power_scale[:, None],  # 1
            (f.max_hp / 150.0)[:, None],  # 1
        ],
        axis=-1,
    )  # (4, 12)

    return ActorObservation(
        self_features=self_features,
        fighter_tokens=fighter_tokens,
        fighter_mask=fighter_mask,
        projectile_tokens=projectile_tokens,
        projectile_mask=projectile_mask,
        zone_tokens=zone_tokens,
        zone_mask=zone_mask,
        pillar_tokens=pillar_tokens,
        pillar_mask=pillar_mask,
        global_features=global_features,
    )


def build_critic_state(state: EnvState, config: EnvConfig, learner_team: jnp.ndarray = jnp.int8(0)) -> CriticState:
    """Build unmasked privileged global state for the asymmetric CTDE critic."""
    f = state.fighters
    p = state.projectiles
    z = state.zones
    pl = state.pillars
    obj = state.objectives
    inv_r = 1.0 / R_ARENA

    cast_prog = jnp.where(
        f.cast_startup > 0, f.cast_timer.astype(jnp.float32) / jnp.maximum(f.cast_startup, 1), 0.0
    )
    # 32 features per fighter (unmasked true state)
    fighter_tokens = jnp.concatenate(
        [
            f.pos * inv_r,  # 3
            f.vel / 20.0,  # 3
            jnp.cos(f.aim)[:, None],  # 1
            jnp.sin(f.aim)[:, None],  # 1
            (f.hp / jnp.maximum(f.max_hp, 1.0))[:, None],  # 1
            (f.max_hp / 150.0)[:, None],  # 1
            f.power_scale[:, None],  # 1
            (f.energy / MAX_ENERGY)[:, None],  # 1
            f.element_mask.astype(jnp.float32),  # 4
            (f.cast_ability.astype(jnp.float32) / 15.0)[:, None],  # 1
            cast_prog[:, None],  # 1
            (f.guard_ticks.astype(jnp.float32) / 8.0)[:, None],  # 1
            (f.dash_ticks.astype(jnp.float32) / 6.0)[:, None],  # 1
            (f.iframe_ticks.astype(jnp.float32) / 4.0)[:, None],  # 1
            jnp.clip(f.empowered_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.ignited_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.wet_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.chilled_ticks.astype(jnp.float32) / 100.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.stunned_ticks.astype(jnp.float32) / 40.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(f.armored_ticks.astype(jnp.float32) / 40.0, 0.0, 1.0)[:, None],  # 1
            jnp.clip(jnp.max(f.cooldowns, axis=-1).astype(jnp.float32) / 120.0, 0.0, 1.0)[:, None],  # 1
            f.active.astype(jnp.float32)[:, None],  # 1
            f.alive.astype(jnp.float32)[:, None],  # 1
            f.team.astype(jnp.float32)[:, None],  # 1
            jnp.clip(f.recovery_ticks.astype(jnp.float32) / 10.0, 0.0, 1.0)[:, None],  # 1
        ],
        axis=-1,
    )  # (4, 32)

    p_elem_oh = jnp.eye(5, dtype=jnp.float32)[jnp.clip(p.element_id, 0, 4)]
    projectile_tokens = jnp.concatenate(
        [
            p.pos * inv_r,  # 3
            p.vel / 30.0,  # 3
            p.team.astype(jnp.float32)[:, None],  # 1
            p_elem_oh,  # 5
            (p.radius / 2.0)[:, None],  # 1
            (p.damage / 30.0)[:, None],  # 1
            _projectile_extra_features(p),
        ],
        axis=-1,
    )  # (32, 19)

    z_kind_oh = jnp.eye(8, dtype=jnp.float32)[jnp.clip(z.kind.astype(jnp.int32) - 1, 0, 7)]
    zone_tokens = jnp.concatenate(
        [
            z.pos * inv_r,  # 3
            (z.radius / 5.0)[:, None],  # 1
            (z.height / 3.0)[:, None],  # 1
            z_kind_oh,  # 8
            z.owner_team.astype(jnp.float32)[:, None],  # 1
        ],
        axis=-1,
    )  # (16, 14)

    pillar_tokens = jnp.concatenate(
        [
            pl.pos * inv_r,  # 3
            (pl.radius / 2.0)[:, None],  # 1
            (pl.height / 3.5)[:, None],  # 1
            pl.is_static.astype(jnp.float32)[:, None],  # 1
            (pl.hp / jnp.maximum(pl.max_hp, 1.0))[:, None],  # 1
            (pl.ttl.astype(jnp.float32) / 160.0)[:, None],  # 1
            pl.owner_team.astype(jnp.float32)[:, None],  # 1
            pl.active.astype(jnp.float32)[:, None],  # 1
        ],
        axis=-1,
    )  # (16, 10)

    t0_hp = jnp.sum(jnp.where((f.team == 0) & f.active, f.hp, 0.0))
    t1_hp = jnp.sum(jnp.where((f.team == 1) & f.active, f.hp, 0.0))
    t0_max = jnp.maximum(jnp.sum(jnp.where((f.team == 0) & f.active, f.max_hp, 0.0)), 1.0)
    t1_max = jnp.maximum(jnp.sum(jnp.where((f.team == 1) & f.active, f.max_hp, 0.0)), 1.0)
    global_features = jnp.array(
        [
            state.tick.astype(jnp.float32) / float(MAX_TICKS),
            obj.shrine_active.astype(jnp.float32),
            obj.shrine_progress,
            obj.shrine_team.astype(jnp.float32),
            obj.shrine_respawn_ticks.astype(jnp.float32) / 400.0,
            obj.storm_active.astype(jnp.float32),
            obj.storm_radius * inv_r,
            config.balance_mode.astype(jnp.float32),
            t0_hp / t0_max,
            t1_hp / t1_max,
            (t0_hp / t0_max) - (t1_hp / t1_max),
            jnp.sum(f.active & f.alive & (f.team == 0)).astype(jnp.float32) * 0.5,
            jnp.sum(f.active & f.alive & (f.team == 1)).astype(jnp.float32) * 0.5,
            jnp.sum(p.active).astype(jnp.float32) / 32.0,
            jnp.sum(z.active).astype(jnp.float32) / 16.0,
            jnp.sum(pl.active & (~pl.is_static)).astype(jnp.float32) / 12.0,
            jnp.asarray(learner_team, dtype=jnp.float32),
        ],
        dtype=jnp.float32,
    )  # (17,)

    return CriticState(
        fighter_tokens=fighter_tokens,
        fighter_mask=f.active & f.alive,
        projectile_tokens=projectile_tokens,
        projectile_mask=p.active,
        zone_tokens=zone_tokens,
        zone_mask=z.active,
        pillar_tokens=pillar_tokens,
        pillar_mask=pl.active,
        global_features=global_features,
    )
