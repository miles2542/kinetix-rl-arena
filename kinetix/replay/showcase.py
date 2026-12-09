"""Scripted real-simulator showcase runner producing a lively 20-30s .kxr match."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from kinetix.replay.codec import AITelemetryFrame, KxrReplay, ReplayRecorder, save_kxr
from kinetix.sim.config import (
    BALANCE_COMPETITIVE,
    angle_to_polar_aim_bin,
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
    default_config,
)
from kinetix.sim.env import make_element_masks_1v1, reset, step
from kinetix.sim.obs import compute_reference_bearing, get_action_mask
from kinetix.sim.types import Action, EnvState

TWO_PI = 2.0 * math.pi


def _angle_to_aim(dx: float, dy: float, ref_ang: float) -> int:
    ang = math.atan2(dy, dx) % TWO_PI
    return int(angle_to_polar_aim_bin(jnp.float32(ang), jnp.float32(ref_ang)))


def _angle_to_move(dx: float, dy: float) -> int:
    ang = math.atan2(dy, dx) % TWO_PI
    sector = int(round(ang / (math.pi / 4.0))) % 8
    return sector + 1


def _incoming_threat(state: EnvState, slot: int, team: int) -> bool:
    """Return True if an enemy projectile is approaching within 4.5m of fighter slot."""
    p_act = np.asarray(state.projectiles.active, dtype=np.bool_)
    if not np.any(p_act):
        return False
    p_team = np.asarray(state.projectiles.team, dtype=np.int32)
    p_pos = np.asarray(state.projectiles.pos, dtype=np.float32)
    f_pos = np.asarray(state.fighters.pos[slot, :2], dtype=np.float32)
    enemy_p = p_act & (p_team != team)
    if not np.any(enemy_p):
        return False
    dists = np.linalg.norm(p_pos[enemy_p, :2] - f_pos[None, :], axis=-1)
    return bool(np.min(dists) < 4.8)


def _synthetic_ai_telemetry(state: EnvState) -> list[AITelemetryFrame]:
    """Compute realistic synthetic AI telemetry (win prob, entropy, attention) for showcase playback."""
    hp = np.asarray(state.fighters.hp, dtype=np.float32)
    mhp = np.asarray(state.fighters.max_hp, dtype=np.float32)
    p_act = np.asarray(state.projectiles.active, dtype=np.bool_)
    z_act = np.asarray(state.zones.active, dtype=np.bool_)
    pl_act = np.asarray(state.pillars.active, dtype=np.bool_) & (
        ~np.asarray(state.pillars.is_static, dtype=np.bool_)
    )

    t0_frac = float(hp[0] / max(1.0, mhp[0]))
    t1_frac = float(hp[2] / max(1.0, mhp[2]))
    wp0 = float(1.0 / (1.0 + math.exp(-4.5 * (t0_frac - t1_frac))))
    wp1 = 1.0 - wp0

    first_proj = int(np.argmax(p_act)) + 4 if np.any(p_act) else 255
    first_zone = int(np.argmax(z_act)) + 36 if np.any(z_act) else 255
    first_pl = int(np.argmax(pl_act)) + 52 if np.any(pl_act) else 68  # 68 = shrine

    frames: list[AITelemetryFrame] = []
    for i in range(4):
        enemy = 2 if i < 2 else 0
        wp = wp0 if i < 2 else wp1
        ent = 0.85 + 0.35 * math.sin(float(state.tick) * 0.08 + i)
        frames.append(
            AITelemetryFrame(
                win_prob=wp,
                entropy=max(0.1, ent),
                attn_target_ids=(enemy, first_proj, first_zone, first_pl),
                attn_weights=(0.55, 0.22 if first_proj != 255 else 0.0, 0.13 if first_zone != 255 else 0.0, 0.10),
            )
        )
    return frames


def run_showcase_match(
    output_path: str | Path | None = None,
    seed: int = 42,
    max_ticks: int = 560,
) -> KxrReplay:
    """Run a lively 20-30s Fire+Earth (slot 0) vs Water+Air (slot 2) showcase duel.

    Exercises:
      - Elemental dashes (Blaze Step ember trail, Gale Vault vertical hop)
      - Earthen Pillar cover + Air Updraft Vault over pillar
      - Reactive FEINT_CANCEL baiting Guard
      - Multiple Cross-Element Reactions (STEAM_VEIL, MAGMA_FRACTURE, SHATTER, SQUALL, FIRESTORM, DUST_DEVIL)
      - Central Spirit Shrine contest (activates at tick 300)
    """
    config = default_config(BALANCE_COMPETITIVE)
    # Slot 0: Fire+Earth (0x05); Slot 2: Water+Air (0x0A)
    masks = make_element_masks_1v1(0x05, 0x0A)
    state = reset(jax.random.PRNGKey(seed), masks, config=config)

    mask_jit = jax.jit(get_action_mask)

    recorder = ReplayRecorder(
        seed=seed,
        config=config,
        policy_ids=("showcase_fire_earth", "inactive", "showcase_water_air", "inactive"),
        policy_elos=(1680.0, 1500.0, 1665.0, 1500.0),
        has_ai_telemetry=True,
    )

    feint_count = 0
    pillar_cast_count = 0

    for t in range(max_ticks):
        if bool(state.done):
            break

        amask = mask_jit(state)
        vmask = np.asarray(amask.verb)
        pos = np.asarray(state.fighters.pos)
        cast_ab = np.asarray(state.fighters.cast_ability)
        cast_tm = np.asarray(state.fighters.cast_timer)
        wet = np.asarray(state.fighters.wet_ticks)
        ign = np.asarray(state.fighters.ignited_ticks)

        p0, p2 = pos[0], pos[2]
        dx02, dy02 = float(p2[0] - p0[0]), float(p2[1] - p0[1])
        dist = math.hypot(dx02, dy02)

        ref_ang, _, _ = compute_reference_bearing(state.fighters)
        aim0 = _angle_to_aim(dx02, dy02, float(ref_ang[0]))
        aim2 = _angle_to_aim(-dx02, -dy02, float(ref_ang[2]))

        # Tactical footsies & orbital spacing, rotating toward Central Shrine around t=280..360
        if 280 <= t <= 360:
            move0 = _angle_to_move(-float(p0[0]), -float(p0[1]))
            move2 = _angle_to_move(-float(p2[0]), -float(p2[1]))
        else:
            # Keep lively 6-10m neutral footsies with periodic flanks
            perp0 = math.atan2(dy02, dx02) + (1.35 if (t // 30) % 2 == 0 else -1.35)
            perp2 = math.atan2(-dy02, -dx02) + (-1.35 if (t // 28) % 2 == 0 else 1.35)
            if dist > 10.5:
                move0 = _angle_to_move(dx02, dy02)
                move2 = _angle_to_move(-dx02, -dy02)
            elif dist < 5.0:
                move0 = _angle_to_move(-dx02, -dy02)
                move2 = _angle_to_move(dx02, dy02)
            else:
                move0 = _angle_to_move(math.cos(perp0), math.sin(perp0))
                move2 = _angle_to_move(math.cos(perp2), math.sin(perp2))

        verb0, tier0 = VERB_IDLE, 1
        verb2, tier2 = VERB_IDLE, 1

        threat0 = _incoming_threat(state, 0, 0)
        threat2 = _incoming_threat(state, 2, 1)

        # Scripted feint-cancel moments for Fire+Earth (Inferno Drop startup -> cancel at tick >= 2)
        if feint_count < 2 and cast_ab[0] == VERB_FIRE_3 and cast_tm[0] >= 2 and vmask[0, VERB_GUARD_OR_CANCEL]:
            verb0 = VERB_GUARD_OR_CANCEL
            feint_count += 1
        elif feint_count < 2 and (t >= 35 if feint_count == 0 else t >= 170) and vmask[0, VERB_FIRE_3]:
            verb0, tier0 = VERB_FIRE_3, 2
        elif cast_ab[0] == 0:
            # Conserve energy briefly around feint windows so FIRE_3 (30 energy) is guaranteed
            saving_for_feint = (feint_count == 0 and 25 <= t <= 65) or (feint_count == 1 and 160 <= t <= 200)
            if threat0 and vmask[0, VERB_GUARD_OR_CANCEL]:
                verb0 = VERB_GUARD_OR_CANCEL  # Bastion / Cinder Aegis block
            elif saving_for_feint:
                verb0 = VERB_PRIMARY if (t % 12 == 0 and vmask[0, VERB_PRIMARY]) else VERB_IDLE
            elif threat0 and vmask[0, VERB_DASH]:
                verb0 = VERB_DASH  # Blaze Step dodge
            elif (pillar_cast_count < 3 and t >= 12 and (t % 80 < 20)) and vmask[0, VERB_EARTH_2]:
                verb0, tier0 = VERB_EARTH_2, 1  # Earthen Pillar cover
                pillar_cast_count += 1
            elif wet[2] > 0 and vmask[0, VERB_EARTH_1] and (t % 12 == 0):
                verb0 = VERB_EARTH_1  # SHATTER combo
            elif wet[2] > 0 and vmask[0, VERB_FIRE_1] and (t % 10 == 0):
                verb0 = VERB_FIRE_1  # STEAM_VEIL combo
            elif dist < 3.6 and vmask[0, VERB_EARTH_3]:
                verb0 = VERB_EARTH_3
            elif dist < 4.0 and vmask[0, VERB_FIRE_2]:
                verb0 = VERB_FIRE_2
            elif t % 65 == 0 and vmask[0, VERB_DASH]:
                verb0 = VERB_DASH
            elif t % 130 == 95 and vmask[0, VERB_FIRE_3]:
                verb0, tier0 = VERB_FIRE_3, 2 if dist > 5.5 else 1
            elif t % 24 == 0 and vmask[0, VERB_FIRE_1]:
                verb0 = VERB_FIRE_1
            elif t % 28 == 12 and vmask[0, VERB_EARTH_1]:
                verb0 = VERB_EARTH_1
            elif t % 18 == 5 and vmask[0, VERB_PRIMARY]:
                verb0 = VERB_PRIMARY

        # Slot 2 (Water+Air) tactical priority
        if cast_ab[2] == 0:
            if (cast_ab[0] == VERB_FIRE_3 or threat2) and vmask[2, VERB_GUARD_OR_CANCEL]:
                verb2 = VERB_GUARD_OR_CANCEL  # Mirror Ward / Vortex Parry
            elif threat2 and vmask[2, VERB_DASH]:
                verb2 = VERB_DASH  # Gale Vault + Tide Slip dodge
            elif t in (30, 31, 32, 190) and vmask[2, VERB_AIR_2]:
                verb2, tier2 = VERB_AIR_2, 0  # Self Updraft Vault over pillar!
            elif ign[0] > 0 and vmask[2, VERB_WATER_1] and (t % 10 == 0):
                verb2 = VERB_WATER_1  # STEAM_VEIL
            elif wet[0] > 0 and vmask[2, VERB_AIR_1] and (t % 12 == 0):
                verb2 = VERB_AIR_1  # SQUALL
            elif t % 85 == 10 and vmask[2, VERB_AIR_2]:
                verb2, tier2 = VERB_AIR_2, 2  # Vortex -> DUST_DEVIL / FIRESTORM
            elif dist < 5.2 and vmask[2, VERB_AIR_3]:
                verb2 = VERB_AIR_3  # Tempest Gust reflect
            elif t % 115 == 55 and vmask[2, VERB_WATER_3]:
                verb2, tier2 = VERB_WATER_3, 2  # Mist Prison
            elif t % 42 == 15 and vmask[2, VERB_WATER_2] and dist < 8.5:
                verb2 = VERB_WATER_2
            elif t % 22 == 0 and vmask[2, VERB_WATER_1]:
                verb2 = VERB_WATER_1
            elif t % 26 == 13 and vmask[2, VERB_AIR_1]:
                verb2 = VERB_AIR_1
            elif t % 19 == 7 and vmask[2, VERB_PRIMARY]:
                verb2 = VERB_PRIMARY

        act = Action(
            move=jnp.array([move0, 0, move2, 0], dtype=jnp.int32),
            aim=jnp.array([aim0, 0, aim2, 0], dtype=jnp.int32),
            verb=jnp.array([verb0, 0, verb2, 0], dtype=jnp.int32),
            range_tier=jnp.array([tier0, 0, tier2, 0], dtype=jnp.int32),
        )
        state, _rew, _done, info = step(state, act, config)
        recorder.record_tick(state, tick_events=info.events, ai_telemetry=_synthetic_ai_telemetry(state))

    replay = recorder.build_replay(state)
    if output_path is not None:
        save_kxr(replay, output_path)
    return replay
