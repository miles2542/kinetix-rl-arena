"""Byte-exact .kxr v1 (KXR1) binary replay encoder and decoder (Spec Section 3)."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from kinetix.replay.drama import compute_drama_metrics
from kinetix.sim.arena import arena_header_dict, ground_height_at
from kinetix.sim.config import (
    ARENA_ID_DEFAULT,
    BALANCE_MODE_NAMES,
    EVENT_TYPE_NAMES,
    MAX_FIGHTERS,
    STATIC_PILLAR_COUNT,
    TICK_HZ,
    VERB_DASH,
    VERB_GUARD_OR_CANCEL,
    WIN_REASON_NAMES,
    EnvConfig,
    bool4_to_mask_int,
    loadout_name,
)
from kinetix.sim.types import EnvState, TickEvents

KXR_MAGIC: bytes = b"KXR1"
SCHEMA_VERSION: int = 1
POS_SCALE: float = 1000.0
VEL_SCALE: float = 500.0
TWO_PI: float = 2.0 * math.pi

# Binary struct formats (strictly little-endian, exact sizes per Spec Section 3.3)
_PREAMBLE_STRUCT = struct.Struct("<IBBHff")  # 16 bytes
_FIGHTER_STRUCT = struct.Struct("<hhhhhhHHHHBBBBBBBBB7s")  # 36 bytes
_OBJECTIVE_STRUCT = struct.Struct("<HbBHHB3s")  # 12 bytes
_PROJECTILE_STRUCT = struct.Struct("<hhhhhBBBBBB")  # 16 bytes
_ZONE_STRUCT = struct.Struct("<hhhBBBBBB")  # 12 bytes
_PILLAR_STRUCT = struct.Struct("<hhhBBBBBB")  # 12 bytes
_TELEMETRY_STRUCT = struct.Struct("<HHBBBBBBBB")  # 12 bytes

assert _PREAMBLE_STRUCT.size == 16
assert _FIGHTER_STRUCT.size == 36
assert _OBJECTIVE_STRUCT.size == 12
assert _PROJECTILE_STRUCT.size == 16
assert _ZONE_STRUCT.size == 12
assert _PILLAR_STRUCT.size == 12
assert _TELEMETRY_STRUCT.size == 12


@dataclass
class FighterFrame:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    aim: float
    hp: float
    max_hp: float
    energy: float
    state_flags: int
    action_verb: int
    cast_ability: int
    cast_progress: int
    status_bits: int
    los_mask: int
    dash_cd_ticks: int
    guard_cd_ticks: int
    elem_cd_max_pct: int


@dataclass
class ObjectiveFrame:
    shrine_progress: float
    shrine_team: int
    shrine_active: bool
    shrine_respawn_ticks: int
    storm_radius: float
    storm_active: bool


@dataclass
class ProjectileFrame:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    radius: float
    owner_id: int
    element_id: int
    ability_id: int
    flags: int
    id_slot: int


@dataclass
class ZoneFrame:
    x: float
    y: float
    z: float
    radius: float
    height: float
    kind: int
    element_id: int
    owner_team: int
    ttl_ticks: int


@dataclass
class DynPillarFrame:
    x: float
    y: float
    z: float
    radius: float
    height: float
    hp_pct: int
    owner_team: int
    ttl_ticks: int
    slot_id: int


@dataclass
class AITelemetryFrame:
    win_prob: float
    entropy: float
    attn_target_ids: tuple[int, int, int, int]
    attn_weights: tuple[float, float, float, float]


@dataclass
class TickFrame:
    fighters: list[FighterFrame]
    objective: ObjectiveFrame
    projectiles: list[ProjectileFrame]
    zones: list[ZoneFrame]
    dyn_pillars: list[DynPillarFrame]
    ai_telemetry: list[AITelemetryFrame] | None = None


@dataclass
class KxrReplay:
    header: dict[str, Any]
    ticks: list[TickFrame]
    pos_scale: float = POS_SCALE
    vel_scale: float = VEL_SCALE
    has_ai_telemetry: bool = False


def _clamp_i16(val: float) -> int:
    return int(max(-32768, min(32767, round(val))))


def _clamp_u16(val: float) -> int:
    return int(max(0, min(65535, round(val))))


def _clamp_u8(val: float) -> int:
    return int(max(0, min(255, round(val))))


def extract_tick_events(tick: int, tick_events: TickEvents) -> list[dict[str, Any]]:
    """Convert a JAX TickEvents buffer into a list of .kxr JSON event dicts."""
    valid = np.asarray(tick_events.valid)
    if not np.any(valid):
        return []
    ev_types = np.asarray(tick_events.event_type)
    srcs = np.asarray(tick_events.src)
    dsts = np.asarray(tick_events.dst)
    abs_ = np.asarray(tick_events.ability_id)
    rxs = np.asarray(tick_events.reaction_id)
    vals = np.asarray(tick_events.value)
    poss = np.asarray(tick_events.pos)

    out: list[dict[str, Any]] = []
    for idx in np.flatnonzero(valid):
        et = int(ev_types[idx])
        name = EVENT_TYPE_NAMES.get(et)
        if name is None:
            continue
        out.append(
            {
                "tick": int(tick),
                "type": name,
                "src": int(srcs[idx]),
                "dst": int(dsts[idx]),
                "ability_id": int(abs_[idx]),
                "reaction_id": int(rxs[idx]),
                "value": round(float(vals[idx]), 3),
                "x": round(float(poss[idx, 0]), 3),
                "y": round(float(poss[idx, 1]), 3),
                "z": round(float(poss[idx, 2]), 3),
            }
        )
    return out


def env_state_to_tick_frame(
    state: EnvState,
    ai_telemetry: list[AITelemetryFrame] | None = None,
    config: EnvConfig | None = None,
) -> TickFrame:
    """Snapshot a single JAX EnvState into a structured TickFrame."""
    if config is None:
        config = EnvConfig()
    f = state.fighters
    pos = np.asarray(f.pos, dtype=np.float32)
    vel = np.asarray(f.vel, dtype=np.float32)
    aim = np.asarray(f.aim, dtype=np.float32)
    hp = np.asarray(f.hp, dtype=np.float32)
    max_hp = np.asarray(f.max_hp, dtype=np.float32)
    energy = np.asarray(f.energy, dtype=np.float32)
    active = np.asarray(f.active, dtype=np.bool_)
    alive = np.asarray(f.alive, dtype=np.bool_)
    guard_t = np.asarray(f.guard_ticks, dtype=np.int32)
    dash_t = np.asarray(f.dash_ticks, dtype=np.int32)
    emp_t = np.asarray(f.empowered_ticks, dtype=np.int32)
    last_verb = np.asarray(f.last_verb, dtype=np.int32)
    cast_ab = np.asarray(f.cast_ability, dtype=np.int32)
    cast_tm = np.asarray(f.cast_timer, dtype=np.int32)
    cast_su = np.asarray(f.cast_startup, dtype=np.int32)
    ign_t = np.asarray(f.ignited_ticks, dtype=np.int32)
    wet_t = np.asarray(f.wet_ticks, dtype=np.int32)
    chl_t = np.asarray(f.chilled_ticks, dtype=np.int32)
    stn_t = np.asarray(f.stunned_ticks, dtype=np.int32)
    arm_t = np.asarray(f.armored_ticks, dtype=np.int32)
    los_m = np.asarray(f.los_mask, dtype=np.bool_)
    cds = np.asarray(f.cooldowns, dtype=np.int32)
    ground_z = np.asarray(ground_height_at(f.pos[:, :2], config.plinth_height), dtype=np.float32)

    fighters: list[FighterFrame] = []
    for i in range(MAX_FIGHTERS):
        airborne = bool(pos[i, 2] > ground_z[i] + 0.15)
        state_flags = (
            (1 if active[i] else 0)
            | (2 if alive[i] else 0)
            | (4 if guard_t[i] > 0 else 0)
            | (8 if dash_t[i] > 0 else 0)
            | (16 if emp_t[i] > 0 else 0)
            | (32 if airborne else 0)
        )
        status_bits = (
            (1 if ign_t[i] > 0 else 0)
            | (2 if wet_t[i] > 0 else 0)
            | (4 if chl_t[i] > 0 else 0)
            | (8 if stn_t[i] > 0 else 0)
            | (16 if arm_t[i] > 0 else 0)
        )
        los_bits = sum((1 << j) for j in range(MAX_FIGHTERS) if los_m[i, j])
        cast_prog = (
            _clamp_u8(255.0 * cast_tm[i] / max(1, cast_su[i])) if cast_ab[i] > 0 else 0
        )
        max_elem_cd = int(np.max(cds[i, 4:16]))
        elem_cd_pct = _clamp_u8(100.0 * min(1.0, max_elem_cd / 110.0))

        fighters.append(
            FighterFrame(
                x=float(pos[i, 0]),
                y=float(pos[i, 1]),
                z=float(pos[i, 2]),
                vx=float(vel[i, 0]),
                vy=float(vel[i, 1]),
                vz=float(vel[i, 2]),
                aim=float(aim[i] % TWO_PI),
                hp=float(hp[i]),
                max_hp=float(max_hp[i]),
                energy=float(energy[i]),
                state_flags=state_flags,
                action_verb=int(last_verb[i]),
                cast_ability=int(cast_ab[i]),
                cast_progress=cast_prog,
                status_bits=status_bits,
                los_mask=los_bits,
                dash_cd_ticks=_clamp_u8(cds[i, VERB_DASH]),
                guard_cd_ticks=_clamp_u8(cds[i, VERB_GUARD_OR_CANCEL]),
                elem_cd_max_pct=elem_cd_pct,
            )
        )

    o = state.objectives
    objective = ObjectiveFrame(
        shrine_progress=float(o.shrine_progress),
        shrine_team=int(o.shrine_team),
        shrine_active=bool(o.shrine_active),
        shrine_respawn_ticks=int(o.shrine_respawn_ticks),
        storm_radius=float(o.storm_radius),
        storm_active=bool(o.storm_active),
    )

    p = state.projectiles
    p_act = np.asarray(p.active, dtype=np.bool_)
    p_pos = np.asarray(p.pos, dtype=np.float32)
    p_vel = np.asarray(p.vel, dtype=np.float32)
    p_rad = np.asarray(p.radius, dtype=np.float32)
    p_own = np.asarray(p.owner_id, dtype=np.int32)
    p_elm = np.asarray(p.element_id, dtype=np.int32)
    p_ab = np.asarray(p.ability_id, dtype=np.int32)
    p_flg = np.asarray(p.flags, dtype=np.int32)
    projectiles = [
        ProjectileFrame(
            x=float(p_pos[k, 0]),
            y=float(p_pos[k, 1]),
            z=float(p_pos[k, 2]),
            vx=float(p_vel[k, 0]),
            vy=float(p_vel[k, 1]),
            radius=float(p_rad[k]),
            owner_id=max(0, int(p_own[k])),
            element_id=int(p_elm[k]),
            ability_id=int(p_ab[k]),
            flags=int(p_flg[k]),
            id_slot=int(k),
        )
        for k in np.flatnonzero(p_act)
    ]

    z = state.zones
    z_act = np.asarray(z.active, dtype=np.bool_)
    z_pos = np.asarray(z.pos, dtype=np.float32)
    z_rad = np.asarray(z.radius, dtype=np.float32)
    z_h = np.asarray(z.height, dtype=np.float32)
    z_knd = np.asarray(z.kind, dtype=np.int32)
    z_elm = np.asarray(z.element_id, dtype=np.int32)
    z_tm = np.asarray(z.owner_team, dtype=np.int32)
    z_ttl = np.asarray(z.ttl, dtype=np.int32)
    zones = [
        ZoneFrame(
            x=float(z_pos[k, 0]),
            y=float(z_pos[k, 1]),
            z=float(z_pos[k, 2]),
            radius=float(z_rad[k]),
            height=float(z_h[k]),
            kind=int(z_knd[k]),
            element_id=int(z_elm[k]),
            owner_team=max(0, int(z_tm[k])),
            ttl_ticks=_clamp_u8(z_ttl[k]),
        )
        for k in np.flatnonzero(z_act)
    ]

    pl = state.pillars
    pl_act = np.asarray(pl.active, dtype=np.bool_)
    pl_st = np.asarray(pl.is_static, dtype=np.bool_)
    pl_pos = np.asarray(pl.pos, dtype=np.float32)
    pl_rad = np.asarray(pl.radius, dtype=np.float32)
    pl_h = np.asarray(pl.height, dtype=np.float32)
    pl_hp = np.asarray(pl.hp, dtype=np.float32)
    pl_mhp = np.asarray(pl.max_hp, dtype=np.float32)
    pl_tm = np.asarray(pl.owner_team, dtype=np.int32)
    pl_ttl = np.asarray(pl.ttl, dtype=np.int32)
    dyn_pillars = [
        DynPillarFrame(
            x=float(pl_pos[k, 0]),
            y=float(pl_pos[k, 1]),
            z=float(pl_pos[k, 2]),
            radius=float(pl_rad[k]),
            height=float(pl_h[k]),
            hp_pct=_clamp_u8(255.0 * pl_hp[k] / max(1e-3, pl_mhp[k])),
            owner_team=max(0, int(pl_tm[k])),
            ttl_ticks=_clamp_u8(pl_ttl[k]),
            slot_id=int(k),
        )
        for k in np.flatnonzero(pl_act & (~pl_st))
        if int(k) >= STATIC_PILLAR_COUNT
    ]

    return TickFrame(
        fighters=fighters,
        objective=objective,
        projectiles=projectiles,
        zones=zones,
        dyn_pillars=dyn_pillars,
        ai_telemetry=ai_telemetry,
    )


def encode_kxr(replay: KxrReplay, compression_level: int = 3) -> bytes:
    """Encode a KxrReplay into byte-exact KXR1 binary container bytes."""
    total_ticks = len(replay.ticks)
    has_ai = bool(replay.has_ai_telemetry)
    flags = 1 if has_ai else 0
    pos_scale = float(replay.pos_scale)
    vel_scale = float(replay.vel_scale)

    header = dict(replay.header)
    header["schema_version"] = SCHEMA_VERSION
    header["tick_hz"] = TICK_HZ
    header["total_ticks"] = total_ticks
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    buf = bytearray()
    buf += _PREAMBLE_STRUCT.pack(total_ticks, MAX_FIGHTERS, flags, 0, pos_scale, vel_scale)

    for tf in replay.ticks:
        if len(tf.fighters) != MAX_FIGHTERS:
            raise ValueError(f"Expected {MAX_FIGHTERS} fighters per tick, got {len(tf.fighters)}")
        for ff in tf.fighters:
            aim_u16 = _clamp_u16(((ff.aim % TWO_PI) / TWO_PI) * 65536.0) % 65536
            buf += _FIGHTER_STRUCT.pack(
                _clamp_i16(ff.x * pos_scale),
                _clamp_i16(ff.y * pos_scale),
                _clamp_i16(ff.z * pos_scale),
                _clamp_i16(ff.vx * vel_scale),
                _clamp_i16(ff.vy * vel_scale),
                _clamp_i16(ff.vz * vel_scale),
                aim_u16,
                _clamp_u16(ff.hp * 10.0),
                _clamp_u16(ff.max_hp * 10.0),
                _clamp_u16(ff.energy * 10.0),
                _clamp_u8(ff.state_flags),
                _clamp_u8(ff.action_verb),
                _clamp_u8(ff.cast_ability),
                _clamp_u8(ff.cast_progress),
                _clamp_u8(ff.status_bits),
                _clamp_u8(ff.los_mask),
                _clamp_u8(ff.dash_cd_ticks),
                _clamp_u8(ff.guard_cd_ticks),
                _clamp_u8(ff.elem_cd_max_pct),
                b"\x00" * 7,
            )

        ob = tf.objective
        buf += _OBJECTIVE_STRUCT.pack(
            _clamp_u16(ob.shrine_progress * 65535.0),
            int(max(-128, min(127, ob.shrine_team))),
            1 if ob.shrine_active else 0,
            _clamp_u16(ob.shrine_respawn_ticks),
            _clamp_u16(ob.storm_radius * 1000.0),
            1 if ob.storm_active else 0,
            b"\x00" * 3,
        )

        # Sparse projectiles
        buf.append(_clamp_u8(len(tf.projectiles)))
        for pr in tf.projectiles[:255]:
            buf += _PROJECTILE_STRUCT.pack(
                _clamp_i16(pr.x * pos_scale),
                _clamp_i16(pr.y * pos_scale),
                _clamp_i16(pr.z * pos_scale),
                _clamp_i16(pr.vx * vel_scale),
                _clamp_i16(pr.vy * vel_scale),
                _clamp_u8(pr.radius * 100.0),
                _clamp_u8(pr.owner_id),
                _clamp_u8(pr.element_id),
                _clamp_u8(pr.ability_id),
                _clamp_u8(pr.flags),
                _clamp_u8(pr.id_slot),
            )

        # Sparse zones (radius & height scaled by *50.0 -> /50.0 up to 5.1m)
        buf.append(_clamp_u8(len(tf.zones)))
        for zn in tf.zones[:255]:
            buf += _ZONE_STRUCT.pack(
                _clamp_i16(zn.x * pos_scale),
                _clamp_i16(zn.y * pos_scale),
                _clamp_i16(zn.z * pos_scale),
                _clamp_u8(zn.radius * 50.0),
                _clamp_u8(zn.height * 50.0),
                _clamp_u8(zn.kind),
                _clamp_u8(zn.element_id),
                _clamp_u8(zn.owner_team),
                _clamp_u8(zn.ttl_ticks),
            )

        # Sparse dynamic pillars
        buf.append(_clamp_u8(len(tf.dyn_pillars)))
        for pl in tf.dyn_pillars[:255]:
            buf += _PILLAR_STRUCT.pack(
                _clamp_i16(pl.x * pos_scale),
                _clamp_i16(pl.y * pos_scale),
                _clamp_i16(pl.z * pos_scale),
                _clamp_u8(pl.radius * 100.0),
                _clamp_u8(pl.height * 100.0),
                _clamp_u8(pl.hp_pct),
                _clamp_u8(pl.owner_team),
                _clamp_u8(pl.ttl_ticks),
                _clamp_u8(pl.slot_id),
            )

        # Optional AI telemetry block (48 bytes)
        if has_ai:
            tel_list = tf.ai_telemetry
            if tel_list is None or len(tel_list) != MAX_FIGHTERS:
                raise ValueError("has_ai_telemetry=True requires 4 AITelemetryFrame entries per tick")
            for tl in tel_list:
                buf += _TELEMETRY_STRUCT.pack(
                    _clamp_u16(tl.win_prob * 65535.0),
                    _clamp_u16(tl.entropy * 1000.0),
                    _clamp_u8(tl.attn_target_ids[0]),
                    _clamp_u8(tl.attn_target_ids[1]),
                    _clamp_u8(tl.attn_target_ids[2]),
                    _clamp_u8(tl.attn_target_ids[3]),
                    _clamp_u8(tl.attn_weights[0] * 255.0),
                    _clamp_u8(tl.attn_weights[1] * 255.0),
                    _clamp_u8(tl.attn_weights[2] * 255.0),
                    _clamp_u8(tl.attn_weights[3] * 255.0),
                )

    compressor = zstd.ZstdCompressor(level=compression_level)
    compressed = compressor.compress(bytes(buf))
    return KXR_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + compressed


def decode_kxr(data: bytes) -> KxrReplay:
    """Decode a KXR1 binary container into a KxrReplay object."""
    if len(data) < 8 or data[:4] != KXR_MAGIC:
        raise ValueError("Invalid KXR1 magic header")
    (header_len,) = struct.unpack_from("<I", data, 4)
    header_end = 8 + header_len
    if header_end > len(data):
        raise ValueError("Truncated KXR1 header")
    header = json.loads(data[8:header_end].decode("utf-8"))

    decompressor = zstd.ZstdDecompressor()
    payload = decompressor.decompress(data[header_end:])

    offset = 0
    total_ticks, max_fighters, flags, _reserved, pos_scale, vel_scale = _PREAMBLE_STRUCT.unpack_from(
        payload, offset
    )
    offset += _PREAMBLE_STRUCT.size
    has_ai = bool(flags & 1)

    ticks: list[TickFrame] = []
    for _ in range(total_ticks):
        fighters: list[FighterFrame] = []
        for _ in range(max_fighters):
            (
                xi, yi, zi, vxi, vyi, vzi, aim_u16, hp10, mhp10, en10,
                st_fl, act_v, c_ab, c_pr, st_b, los_m, d_cd, g_cd, e_cd, _pad
            ) = _FIGHTER_STRUCT.unpack_from(payload, offset)
            offset += _FIGHTER_STRUCT.size
            fighters.append(
                FighterFrame(
                    x=xi / pos_scale,
                    y=yi / pos_scale,
                    z=zi / pos_scale,
                    vx=vxi / vel_scale,
                    vy=vyi / vel_scale,
                    vz=vzi / vel_scale,
                    aim=aim_u16 * TWO_PI / 65536.0,
                    hp=hp10 / 10.0,
                    max_hp=mhp10 / 10.0,
                    energy=en10 / 10.0,
                    state_flags=st_fl,
                    action_verb=act_v,
                    cast_ability=c_ab,
                    cast_progress=c_pr,
                    status_bits=st_b,
                    los_mask=los_m,
                    dash_cd_ticks=d_cd,
                    guard_cd_ticks=g_cd,
                    elem_cd_max_pct=e_cd,
                )
            )

        (
            sh_prog_u16, sh_team, sh_act, sh_resp, st_rad_mm, st_act, _opad
        ) = _OBJECTIVE_STRUCT.unpack_from(payload, offset)
        offset += _OBJECTIVE_STRUCT.size
        objective = ObjectiveFrame(
            shrine_progress=sh_prog_u16 / 65535.0,
            shrine_team=sh_team,
            shrine_active=bool(sh_act),
            shrine_respawn_ticks=sh_resp,
            storm_radius=st_rad_mm / 1000.0,
            storm_active=bool(st_act),
        )

        num_proj = payload[offset]
        offset += 1
        projectiles: list[ProjectileFrame] = []
        for _ in range(num_proj):
            (
                px, py, pz, pvx, pvy, r_cm, own, elm, ab, flg, slot
            ) = _PROJECTILE_STRUCT.unpack_from(payload, offset)
            offset += _PROJECTILE_STRUCT.size
            projectiles.append(
                ProjectileFrame(
                    x=px / pos_scale,
                    y=py / pos_scale,
                    z=pz / pos_scale,
                    vx=pvx / vel_scale,
                    vy=pvy / vel_scale,
                    radius=r_cm / 100.0,
                    owner_id=own,
                    element_id=elm,
                    ability_id=ab,
                    flags=flg,
                    id_slot=slot,
                )
            )

        num_zones = payload[offset]
        offset += 1
        zones: list[ZoneFrame] = []
        for _ in range(num_zones):
            (
                zx, zy, zz, r50, h50, kind, elm, tm, ttl
            ) = _ZONE_STRUCT.unpack_from(payload, offset)
            offset += _ZONE_STRUCT.size
            zones.append(
                ZoneFrame(
                    x=zx / pos_scale,
                    y=zy / pos_scale,
                    z=zz / pos_scale,
                    radius=r50 / 50.0,
                    height=h50 / 50.0,
                    kind=kind,
                    element_id=elm,
                    owner_team=tm,
                    ttl_ticks=ttl,
                )
            )

        num_pillars = payload[offset]
        offset += 1
        dyn_pillars: list[DynPillarFrame] = []
        for _ in range(num_pillars):
            (
                plx, ply, plz, r_cm, h_cm, hp_pct, tm, ttl, slot
            ) = _PILLAR_STRUCT.unpack_from(payload, offset)
            offset += _PILLAR_STRUCT.size
            dyn_pillars.append(
                DynPillarFrame(
                    x=plx / pos_scale,
                    y=ply / pos_scale,
                    z=plz / pos_scale,
                    radius=r_cm / 100.0,
                    height=h_cm / 100.0,
                    hp_pct=hp_pct,
                    owner_team=tm,
                    ttl_ticks=ttl,
                    slot_id=slot,
                )
            )

        ai_tel: list[AITelemetryFrame] | None = None
        if has_ai:
            ai_tel = []
            for _ in range(max_fighters):
                (
                    wp_u16, ent_u16, a0, a1, a2, a3, w0, w1, w2, w3
                ) = _TELEMETRY_STRUCT.unpack_from(payload, offset)
                offset += _TELEMETRY_STRUCT.size
                ai_tel.append(
                    AITelemetryFrame(
                        win_prob=wp_u16 / 65535.0,
                        entropy=ent_u16 / 1000.0,
                        attn_target_ids=(a0, a1, a2, a3),
                        attn_weights=(w0 / 255.0, w1 / 255.0, w2 / 255.0, w3 / 255.0),
                    )
                )

        ticks.append(
            TickFrame(
                fighters=fighters,
                objective=objective,
                projectiles=projectiles,
                zones=zones,
                dyn_pillars=dyn_pillars,
                ai_telemetry=ai_tel,
            )
        )

    if offset != len(payload):
        raise ValueError(f"Trailing bytes in KXR1 payload: parsed {offset} of {len(payload)}")

    return KxrReplay(
        header=header,
        ticks=ticks,
        pos_scale=pos_scale,
        vel_scale=vel_scale,
        has_ai_telemetry=has_ai,
    )


def save_kxr(replay: KxrReplay, path: str | Path, compression_level: int = 3) -> Path:
    """Encode and write a .kxr replay file to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encode_kxr(replay, compression_level=compression_level))
    return out_path


def load_kxr(path: str | Path) -> KxrReplay:
    """Load and decode a .kxr replay file from disk."""
    return decode_kxr(Path(path).read_bytes())


@dataclass
class ReplayRecorder:
    """Stateful recorder that captures EnvState + StepInfo ticks and builds a KxrReplay."""

    seed: int
    config: EnvConfig
    policy_ids: tuple[str, str, str, str] = ("scripted_0", "scripted_1", "scripted_2", "scripted_3")
    policy_elos: tuple[float, float, float, float] = (1500.0, 1500.0, 1500.0, 1500.0)
    has_ai_telemetry: bool = False
    _ticks: list[TickFrame] = field(default_factory=list)
    _events: list[dict[str, Any]] = field(default_factory=list)
    _t0_hp_frac: list[float] = field(default_factory=list)
    _t1_hp_frac: list[float] = field(default_factory=list)
    _t0_win_prob: list[float] = field(default_factory=list)
    _initial_fighters_meta: list[dict[str, Any]] | None = None

    def record_tick(
        self,
        state: EnvState,
        tick_events: TickEvents | None = None,
        ai_telemetry: list[AITelemetryFrame] | None = None,
    ) -> None:
        if self._initial_fighters_meta is None:
            f = state.fighters
            act = np.asarray(f.active, dtype=np.bool_)
            tm = np.asarray(f.team, dtype=np.int32)
            masks = np.asarray(bool4_to_mask_int(f.element_mask), dtype=np.int32)
            self._initial_fighters_meta = [
                {
                    "slot": i,
                    "team": int(tm[i]),
                    "active": bool(act[i]),
                    "element_mask": int(masks[i]),
                    "loadout_name": loadout_name(int(masks[i])),
                    "policy_id": self.policy_ids[i],
                    "policy_elo": float(self.policy_elos[i]),
                }
                for i in range(MAX_FIGHTERS)
            ]

        tick_idx = len(self._ticks)
        frame = env_state_to_tick_frame(state, ai_telemetry=ai_telemetry if self.has_ai_telemetry else None, config=self.config)
        self._ticks.append(frame)

        if tick_events is not None:
            self._events.extend(extract_tick_events(tick_idx, tick_events))

        # Track HP fractions for drama scoring
        f = state.fighters
        act = np.asarray(f.active, dtype=np.bool_)
        tm = np.asarray(f.team, dtype=np.int32)
        hp = np.asarray(f.hp, dtype=np.float32)
        mhp = np.asarray(f.max_hp, dtype=np.float32)
        t0_m = act & (tm == 0)
        t1_m = act & (tm == 1)
        self._t0_hp_frac.append(float(np.sum(hp[t0_m]) / max(1.0, np.sum(mhp[t0_m]))))
        self._t1_hp_frac.append(float(np.sum(hp[t1_m]) / max(1.0, np.sum(mhp[t1_m]))))
        if ai_telemetry is not None:
            self._t0_win_prob.append(float(ai_telemetry[0].win_prob))

    def build_replay(self, final_state: EnvState) -> KxrReplay:
        winner = int(final_state.winner_team)
        reason = WIN_REASON_NAMES.get(int(final_state.win_reason), "ongoing")
        bmode = BALANCE_MODE_NAMES.get(int(self.config.balance_mode), "competitive")
        drama = compute_drama_metrics(
            events=self._events,
            team0_hp_frac=np.array(self._t0_hp_frac, dtype=np.float32),
            team1_hp_frac=np.array(self._t1_hp_frac, dtype=np.float32),
            winner_team=winner,
            win_prob_team0=np.array(self._t0_win_prob, dtype=np.float32)
            if self._t0_win_prob
            else None,
            overtime_start_tick=int(self.config.storm_start_tick),
        )
        header = {
            "schema_version": SCHEMA_VERSION,
            "tick_hz": TICK_HZ,
            "total_ticks": len(self._ticks),
            "arena_id": ARENA_ID_DEFAULT,
            "balance_mode": bmode,
            "winner_team": winner,
            "win_reason": reason,
            "seed": int(self.seed),
            "arena": arena_header_dict(self.config),
            "fighters": self._initial_fighters_meta or [],
            "events": self._events,
            "drama_metrics": drama,
        }
        return KxrReplay(
            header=header,
            ticks=self._ticks,
            pos_scale=POS_SCALE,
            vel_scale=VEL_SCALE,
            has_ai_telemetry=self.has_ai_telemetry,
        )
