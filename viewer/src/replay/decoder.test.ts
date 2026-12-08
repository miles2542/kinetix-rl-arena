import { describe, expect, it } from 'vitest';
import { DEFAULT_ARENA_GEOMETRY, STATE_FLAGS, STATUS_BITS, ZONE_KINDS } from './constants';
import { KxrDecodeError, decodeKxr } from './decoder';
import { encodeKxr, wrapRawZstdFrame } from './encoder';
import { interpolateReplay, slerpAngle } from './interpolate';
import { buildAvatarExhibitionBinary, buildShowcaseDuelBinary } from './synthetic';
import type { KxrFrame, KxrHeader } from './types';
import { decompress } from 'fzstd';

describe('KXR1 binary codec', () => {
  it('wraps raw payloads in a valid multi-block RFC 8878 Zstd frame', () => {
    const raw = new Uint8Array(200_000);
    for (let i = 0; i < raw.length; i++) raw[i] = (i * 31) & 0xff;
    const zstd = wrapRawZstdFrame(raw);
    const out = decompress(zstd);
    expect(out.byteLength).toBe(raw.byteLength);
    expect(out[0]).toBe(raw[0]);
    expect(out[199_999]).toBe(raw[199_999]);
  });

  it('round-trips every byte-exact field of Section 3 (with AI telemetry)', () => {
    const header: KxrHeader = {
      schema_version: 1,
      tick_hz: 20,
      total_ticks: 1,
      arena_id: 0,
      balance_mode: 'competitive',
      winner_team: 0,
      win_reason: 'ko',
      seed: 42,
      arena: DEFAULT_ARENA_GEOMETRY,
      fighters: [
        { slot: 0, team: 0, active: true, element_mask: 5, loadout_name: 'Fire+Earth', policy_id: 'p0', policy_elo: 1640 },
      ],
      events: [
        { tick: 0, type: 'reaction', src: 0, dst: 2, ability_id: 4, reaction_id: 2, value: 18.5, x: 3.2, y: -1.4, z: 0 },
      ],
    };

    const frame: KxrFrame = {
      tick: 0,
      fighters: [
        {
          slot: 0,
          x: -12.345,
          y: 7.891,
          z: 1.234,
          vx: -4.5,
          vy: 8.25,
          vz: 5.5,
          aim: Math.PI * 1.25,
          hp: 87.3,
          maxHp: 100.0,
          energy: 64.5,
          stateFlags: STATE_FLAGS.ACTIVE | STATE_FLAGS.ALIVE | STATE_FLAGS.EMPOWERED,
          actionVerb: 6,
          castAbility: 6,
          castProgress: 0.6,
          statusBits: STATUS_BITS.IGNITED | STATUS_BITS.ARMORED,
          losMask: 0x05,
          dashCdTicks: 24,
          guardCdTicks: 18,
          elemCdMaxPct: 0.75,
        },
        {
          slot: 1,
          x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, aim: 0, hp: 0, maxHp: 100, energy: 0,
          stateFlags: 0, actionVerb: 0, castAbility: 0, castProgress: 0, statusBits: 0,
          losMask: 0, dashCdTicks: 0, guardCdTicks: 0, elemCdMaxPct: 0,
        },
        {
          slot: 2,
          x: 5.1, y: -3.2, z: 0.0, vx: 1.2, vy: -2.4, vz: 0, aim: 0.5, hp: 52.1, maxHp: 100, energy: 40.0,
          stateFlags: STATE_FLAGS.ACTIVE | STATE_FLAGS.ALIVE | STATE_FLAGS.GUARDING,
          actionVerb: 3, castAbility: 0, castProgress: 0, statusBits: STATUS_BITS.WET,
          losMask: 0x05, dashCdTicks: 0, guardCdTicks: 40, elemCdMaxPct: 0.2,
        },
        {
          slot: 3,
          x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, aim: 0, hp: 0, maxHp: 100, energy: 0,
          stateFlags: 0, actionVerb: 0, castAbility: 0, castProgress: 0, statusBits: 0,
          losMask: 0, dashCdTicks: 0, guardCdTicks: 0, elemCdMaxPct: 0,
        },
      ],
      objective: {
        shrineProgress: 0.75,
        shrineTeam: -1,
        shrineActive: true,
        shrineRespawnTicks: 120,
        stormRadius: 11.45,
        stormActive: true,
      },
      projectiles: [
        { x: 1.5, y: -2.5, z: 0.9, vx: 12.0, vy: -6.0, radius: 0.45, ownerId: 0, elementId: 0, abilityId: 4, flags: 1, idSlot: 7 },
      ],
      zones: [
        { x: -0.5, y: 3.0, z: 0.0, radius: 2.8, height: 2.4, kind: ZONE_KINDS.STEAM, elementId: 1, ownerTeam: 0, ttlTicks: 30 },
      ],
      dynPillars: [
        { x: 2.0, y: 1.0, z: 0.0, radius: 0.9, height: 1.0, hpPct: 0.8, ownerTeam: 0, ttlTicks: 90, slotId: 4 },
      ],
      ai: [
        { winProb: 0.675, entropy: 1.234, attnTargetIds: [2, 11, 36, 68], attnWeights: [0.8, 0.5, 0.3, 0.1] },
        { winProb: 0.5, entropy: 0, attnTargetIds: [255, 255, 255, 255], attnWeights: [0, 0, 0, 0] },
        { winProb: 0.325, entropy: 0.912, attnTargetIds: [0, 56, 255, 255], attnWeights: [0.9, 0.4, 0, 0] },
        { winProb: 0.5, entropy: 0, attnTargetIds: [255, 255, 255, 255], attnWeights: [0, 0, 0, 0] },
      ],
    };

    const encoded = encodeKxr(header, [frame]);
    const decoded = decodeKxr(encoded, 'unit.kxr');

    expect(decoded.hasAiTelemetry).toBe(true);
    expect(decoded.frames).toHaveLength(1);
    const f0 = decoded.frames[0].fighters[0];
    expect(f0.x).toBeCloseTo(-12.345, 3);
    expect(f0.y).toBeCloseTo(7.891, 3);
    expect(f0.z).toBeCloseTo(1.234, 3);
    expect(f0.vx).toBeCloseTo(-4.5, 2);
    expect(f0.vy).toBeCloseTo(8.25, 2);
    expect(f0.vz).toBeCloseTo(5.5, 2);
    expect(f0.aim).toBeCloseTo(Math.PI * 1.25, 3);
    expect(f0.hp).toBeCloseTo(87.3, 1);
    expect(f0.energy).toBeCloseTo(64.5, 1);
    expect(f0.stateFlags).toBe(frame.fighters[0].stateFlags);
    expect(f0.statusBits).toBe(frame.fighters[0].statusBits);
    expect(f0.losMask).toBe(0x05);

    const obj = decoded.frames[0].objective;
    expect(obj.shrineProgress).toBeCloseTo(0.75, 3);
    expect(obj.shrineTeam).toBe(-1);
    expect(obj.shrineActive).toBe(true);
    expect(obj.stormRadius).toBeCloseTo(11.45, 3);
    expect(obj.stormActive).toBe(true);

    expect(decoded.frames[0].projectiles[0].radius).toBeCloseTo(0.45, 2);
    expect(decoded.frames[0].projectiles[0].idSlot).toBe(7);
    expect(decoded.frames[0].zones[0].radius).toBeCloseTo(2.8, 2);
    expect(decoded.frames[0].zones[0].height).toBeCloseTo(2.4, 2);
    expect(decoded.frames[0].dynPillars[0].hpPct).toBeCloseTo(0.8, 2);

    const ai0 = decoded.frames[0].ai![0];
    expect(ai0.winProb).toBeCloseTo(0.675, 3);
    expect(ai0.entropy).toBeCloseTo(1.234, 3);
    expect(ai0.attnTargetIds).toEqual([2, 11, 36, 68]);
    expect(ai0.attnWeights[0]).toBeCloseTo(0.8, 2);
  });

  it('rejects invalid magic bytes cleanly', () => {
    const bad = new Uint8Array([0x00, 0x01, 0x02, 0x03, 0, 0, 0, 0]);
    expect(() => decodeKxr(bad)).toThrow(KxrDecodeError);
  });

  it('decodes both built-in synthetic showcase binaries cleanly', () => {
    const duel = decodeKxr(buildShowcaseDuelBinary(), 'showcase-duel.kxr');
    expect(duel.frames).toHaveLength(500);
    expect(duel.hasAiTelemetry).toBe(true);
    expect(duel.header.events.some((e) => e.type === 'feint_cancel')).toBe(true);
    expect(duel.header.events.some((e) => e.type === 'reaction' && e.reaction_id === 2)).toBe(true);
    expect(duel.header.events.some((e) => e.type === 'ko')).toBe(true);

    const avatar = decodeKxr(buildAvatarExhibitionBinary(), 'avatar-exhibition.kxr');
    expect(avatar.frames).toHaveLength(400);
    expect(avatar.header.balance_mode).toBe('unbound_avatar');
  });

  it('interpolates aim angles across the 0 / 2pi wrap boundary via shortest arc', () => {
    const mid = slerpAngle(0.1, Math.PI * 2 - 0.1, 0.5);
    expect(Math.min(mid, Math.PI * 2 - mid)).toBeLessThan(0.01);

    const duel = decodeKxr(buildShowcaseDuelBinary());
    const state = interpolateReplay(duel, 4.225);
    expect(state.tickIndex).toBe(84);
    expect(state.alpha).toBeCloseTo(0.5, 4);
    expect(state.fighters[2].z).toBeGreaterThan(1.0); // Vaulting over pillar!

    // Empty replay and NaN time safety
    const empty = decodeKxr(encodeKxr(duel.header, []));
    expect(empty.frames).toHaveLength(0);
    expect(interpolateReplay(empty, Number.NaN).fighters).toEqual([]);
  });
});
