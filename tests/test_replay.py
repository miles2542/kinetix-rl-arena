"""Byte-exact .kxr v1 binary container, round-trip, drama scorer, and showcase tests."""

from __future__ import annotations

import json
import struct

import numpy as np
import zstandard as zstd

from kinetix.replay import (
    KXR_MAGIC,
    POS_SCALE,
    VEL_SCALE,
    AITelemetryFrame,
    DynPillarFrame,
    FighterFrame,
    KxrReplay,
    ObjectiveFrame,
    ProjectileFrame,
    TickFrame,
    ZoneFrame,
    compute_drama_metrics,
    decode_kxr,
    encode_kxr,
    load_kxr,
    run_showcase_match,
    save_kxr,
)


def test_curriculum_geometry_round_trips_with_matching_airborne_flags():
    import jax
    import jax.numpy as jnp

    from kinetix.replay.codec import ReplayRecorder
    from kinetix.sim import default_config, make_element_masks_1v1, reset

    cfg = default_config()._replace(arena_radius=jnp.float32(10.0), enable_monoliths=jnp.bool_(False), plinth_height=jnp.float32(0.0))
    state = reset(jax.random.PRNGKey(101), make_element_masks_1v1(1, 2), config=cfg)
    state = state._replace(fighters=state.fighters._replace(pos=state.fighters.pos.at[0].set(jnp.array([0.0, 8.5, 0.5]))))
    recorder = ReplayRecorder(seed=101, config=cfg)
    recorder.record_tick(state)
    replay = recorder.build_replay(state)
    decoded = decode_kxr(encode_kxr(replay))
    assert decoded.header['arena']['radius'] == 10.0
    assert decoded.header['arena']['monoliths'] == []
    assert decoded.header['arena']['plinths'] == []
    assert decoded.ticks[0].fighters[0].state_flags & 32


def _sample_replay(with_ai: bool) -> KxrReplay:
    fighters = [
        FighterFrame(
            x=-4.125 + i * 2.5,
            y=1.25 - i * 0.5,
            z=0.0 if i % 2 == 0 else 1.2,
            vx=3.5,
            vy=-1.5,
            vz=2.0,
            aim=0.75 * i,
            hp=82.5,
            max_hp=100.0,
            energy=64.0,
            state_flags=0b00101011,
            action_verb=4,
            cast_ability=6,
            cast_progress=128,
            status_bits=0b00010101,
            los_mask=0b1111,
            dash_cd_ticks=20,
            guard_cd_ticks=15,
            elem_cd_max_pct=72,
        )
        for i in range(4)
    ]
    obj = ObjectiveFrame(
        shrine_progress=0.5,
        shrine_team=0,
        shrine_active=True,
        shrine_respawn_ticks=0,
        storm_radius=12.5,
        storm_active=True,
    )
    projs = [
        ProjectileFrame(
            x=1.2, y=-2.3, z=0.9, vx=18.0, vy=-4.0, radius=0.45,
            owner_id=0, element_id=0, ability_id=4, flags=0x24, id_slot=3,
        )
    ]
    zones = [
        ZoneFrame(
            x=3.0, y=1.0, z=0.0, radius=2.8, height=2.4,
            kind=3, element_id=1, owner_team=0, ttl_ticks=25,
        )
    ]
    pillars = [
        DynPillarFrame(
            x=-2.0, y=4.0, z=0.0, radius=0.9, height=1.0,
            hp_pct=200, owner_team=1, ttl_ticks=120, slot_id=4,
        )
    ]
    ai_tel = (
        [
            AITelemetryFrame(
                win_prob=0.62 if i < 2 else 0.38,
                entropy=1.125,
                attn_target_ids=(2, 4, 36, 52),
                attn_weights=(0.5, 0.25, 0.15, 0.10),
            )
            for i in range(4)
        ]
        if with_ai
        else None
    )
    tf = TickFrame(
        fighters=fighters,
        objective=obj,
        projectiles=projs,
        zones=zones,
        dyn_pillars=pillars,
        ai_telemetry=ai_tel,
    )
    header = {
        "schema_version": 1,
        "tick_hz": 20,
        "total_ticks": 1,
        "arena_id": 0,
        "balance_mode": "competitive",
        "winner_team": 0,
        "win_reason": "ko",
        "seed": 42,
        "arena": {"radius": 16.0, "monoliths": [], "plinths": [], "shrine": {"x": 0.0, "y": 0.0, "r": 2.4}},
        "fighters": [],
        "events": [],
        "drama_metrics": {},
    }
    return KxrReplay(header=header, ticks=[tf], has_ai_telemetry=with_ai)


def test_kxr_byte_layout_and_roundtrip_with_and_without_ai():
    for with_ai in (False, True):
        rep = _sample_replay(with_ai)
        raw = encode_kxr(rep)
        assert raw[:4] == KXR_MAGIC
        (header_len,) = struct.unpack_from("<I", raw, 4)
        parsed_header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        assert parsed_header["schema_version"] == 1
        assert parsed_header["total_ticks"] == 1

        # Verify exact uncompressed payload byte length per Spec Section 3.3:
        # 16 (preamble) + 144 (4*36 fighters) + 12 (objective)
        # + (1 + 1*16 proj) + (1 + 1*12 zones) + (1 + 1*12 pillars) + (48 if with_ai else 0)
        payload = zstd.ZstdDecompressor().decompress(raw[8 + header_len :])
        expected_len = 16 + 144 + 12 + (1 + 16) + (1 + 12) + (1 + 12) + (48 if with_ai else 0)
        assert len(payload) == expected_len

        dec = decode_kxr(raw)
        assert dec.has_ai_telemetry == with_ai
        assert dec.pos_scale == POS_SCALE
        assert dec.vel_scale == VEL_SCALE
        assert len(dec.ticks) == 1
        f0 = dec.ticks[0].fighters[0]
        assert abs(f0.x - rep.ticks[0].fighters[0].x) <= 0.001
        assert abs(f0.hp - 82.5) <= 0.1
        assert f0.state_flags == 0b00101011
        assert f0.los_mask == 0b1111
        assert abs(dec.ticks[0].zones[0].radius - 2.8) <= 0.02
        assert dec.ticks[0].dyn_pillars[0].slot_id == 4
        if with_ai:
            assert dec.ticks[0].ai_telemetry is not None
            assert abs(dec.ticks[0].ai_telemetry[0].win_prob - 0.62) < 1e-3
            assert dec.ticks[0].ai_telemetry[0].attn_target_ids == (2, 4, 36, 52)
        else:
            assert dec.ticks[0].ai_telemetry is None


def test_drama_metrics_computation():
    events = [
        {"type": "reaction", "reaction_id": 1},
        {"type": "reaction", "reaction_id": 2},
        {"type": "feint_cancel"},
    ]
    t0 = np.linspace(0.4, 0.9, 100)
    t1 = np.linspace(0.9, 0.0, 100)
    metrics = compute_drama_metrics(events, t0, t1, winner_team=0)
    assert metrics["reaction_combo_count"] == 2
    assert metrics["feint_bait_count"] == 1
    assert metrics["comeback_hp_deficit"] >= 0.49
    assert 0.0 < metrics["composite_drama_score"] <= 1.0


def test_policy_macro_cadence_keeps_every_replay_tick(tmp_path):
    import jax
    import jax.numpy as jnp
    from kinetix.rl.networks import NetworkConfig, init_rl_params
    from kinetix.rl.rollout import rollout_to_kxr
    from kinetix.sim.config import default_config

    cfg = NetworkConfig(d_model=24, num_heads=2, num_attn_layers=1, gru_hidden=32)
    params = init_rl_params(jax.random.PRNGKey(940), cfg)
    for terminal_tick in (1, 3, 4):
        path = tmp_path / f"cadence_{terminal_tick}.kxr"
        rollout_to_kxr(params, net_config=cfg, env_config=default_config()._replace(max_ticks=jnp.int32(terminal_tick)), max_ticks=6, action_repeat=2, output_path=path)
        replay = load_kxr(path)
        assert len(replay.ticks) == terminal_tick
        assert replay.header["tick_hz"] == 20


def test_showcase_match_end_to_end(tmp_path):
    out_file = tmp_path / "showcase.kxr"
    rep = run_showcase_match(output_path=out_file, seed=42, max_ticks=500)
    assert out_file.exists()
    loaded = load_kxr(out_file)
    assert len(loaded.ticks) == len(rep.ticks) >= 100
    assert loaded.has_ai_telemetry is True
    ev_types = {e["type"] for e in loaded.header["events"]}
    assert "dash" in ev_types
    assert "pillar_spawn" in ev_types
    assert "feint_cancel" in ev_types
    assert "reaction" in ev_types
    # Verify compact file size (< 150 KB for a 25s showcase)
    assert out_file.stat().st_size < 150_000
