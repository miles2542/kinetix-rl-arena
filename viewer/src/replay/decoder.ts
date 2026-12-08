import { decompress } from 'fzstd';
import { DEFAULT_ARENA_GEOMETRY, KXR_MAGIC } from './constants';
import type {
  AiTelemetryTick,
  DynPillarTick,
  FighterTick,
  KxrFrame,
  KxrHeader,
  KxrReplay,
  ObjectiveTick,
  ProjectileTick,
  ZoneTick,
} from './types';

const TWO_PI = Math.PI * 2;
const textDecoder = new TextDecoder('utf-8');

export class KxrDecodeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'KxrDecodeError';
  }
}

export function decodeKxr(input: ArrayBuffer | Uint8Array, name = 'replay.kxr'): KxrReplay {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 8) {
    throw new KxrDecodeError(`File too small (${bytes.byteLength} bytes)`);
  }

  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== KXR_MAGIC) {
    throw new KxrDecodeError(`Invalid magic "${magic}", expected "${KXR_MAGIC}"`);
  }

  const outerView = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = outerView.getUint32(4, true);
  if (8 + headerLen > bytes.byteLength) {
    throw new KxrDecodeError(`Truncated header: headerLen=${headerLen}, fileSize=${bytes.byteLength}`);
  }

  const headerJson = textDecoder.decode(bytes.subarray(8, 8 + headerLen));
  let header: KxrHeader;
  try {
    header = JSON.parse(headerJson) as KxrHeader;
  } catch (err) {
    throw new KxrDecodeError(`Invalid JSON header: ${err instanceof Error ? err.message : String(err)}`);
  }

  if (!header.arena) {
    header.arena = DEFAULT_ARENA_GEOMETRY;
  }
  if (!Array.isArray(header.events)) {
    header.events = [];
  }
  if (!Array.isArray(header.fighters)) {
    header.fighters = [];
  }

  const compressedPayload = bytes.subarray(8 + headerLen);
  if (compressedPayload.byteLength === 0) {
    throw new KxrDecodeError('Missing compressed binary payload');
  }

  let payload: Uint8Array;
  try {
    payload = decompress(compressedPayload);
  } catch (err) {
    throw new KxrDecodeError(
      `Zstd decompression failed: ${err instanceof Error ? err.message : String(err)}`
    );
  }

  if (payload.byteLength < 16) {
    throw new KxrDecodeError(`Decompressed payload too small (${payload.byteLength} bytes)`);
  }

  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  let offset = 0;

  const totalTicks = view.getUint32(offset, true);
  offset += 4;
  const maxFighters = view.getUint8(offset);
  offset += 1;
  const flags = view.getUint8(offset);
  offset += 1;
  offset += 2; // reserved uint16
  const posScale = view.getFloat32(offset, true);
  offset += 4;
  const velScale = view.getFloat32(offset, true);
  offset += 4;

  if (posScale <= 0 || !Number.isFinite(posScale) || velScale <= 0 || !Number.isFinite(velScale)) {
    throw new KxrDecodeError(`Invalid scales: posScale=${posScale}, velScale=${velScale}`);
  }

  const hasAiTelemetry = (flags & 1) !== 0;
  const minBytesPerTick = maxFighters * 36 + 12 + 3 + (hasAiTelemetry ? maxFighters * 12 : 0);
  if (16 + totalTicks * minBytesPerTick > payload.byteLength) {
    throw new KxrDecodeError(
      `Payload too small for ${totalTicks} ticks (need at least ${16 + totalTicks * minBytesPerTick} bytes, got ${payload.byteLength})`
    );
  }
  const invPosScale = 1 / posScale;
  const invVelScale = 1 / velScale;

  const frames: KxrFrame[] = new Array(totalTicks);

  for (let t = 0; t < totalTicks; t++) {
    const fighters: FighterTick[] = new Array(maxFighters);
    for (let f = 0; f < maxFighters; f++) {
      if (offset + 36 > payload.byteLength) {
        throw new KxrDecodeError(`Truncated fighter block at tick ${t}, slot ${f}`);
      }
      const x = view.getInt16(offset, true) * invPosScale;
      const y = view.getInt16(offset + 2, true) * invPosScale;
      const z = view.getInt16(offset + 4, true) * invPosScale;
      const vx = view.getInt16(offset + 6, true) * invVelScale;
      const vy = view.getInt16(offset + 8, true) * invVelScale;
      const vz = view.getInt16(offset + 10, true) * invVelScale;
      const aim = (view.getUint16(offset + 12, true) * TWO_PI) / 65536;
      const hp = view.getUint16(offset + 14, true) / 10;
      const maxHp = view.getUint16(offset + 16, true) / 10;
      const energy = view.getUint16(offset + 18, true) / 10;
      const stateFlags = view.getUint8(offset + 20);
      const actionVerb = view.getUint8(offset + 21);
      const castAbility = view.getUint8(offset + 22);
      const castProgress = view.getUint8(offset + 23) / 255;
      const statusBits = view.getUint8(offset + 24);
      const losMask = view.getUint8(offset + 25);
      const dashCdTicks = view.getUint8(offset + 26);
      const guardCdTicks = view.getUint8(offset + 27);
      const elemCdMaxPct = view.getUint8(offset + 28) / 255;
      // bytes 29..35 are pad[7]
      offset += 36;

      fighters[f] = {
        slot: f,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        aim,
        hp,
        maxHp,
        energy,
        stateFlags,
        actionVerb,
        castAbility,
        castProgress,
        statusBits,
        losMask,
        dashCdTicks,
        guardCdTicks,
        elemCdMaxPct,
      };
    }

    if (offset + 12 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated objective block at tick ${t}`);
    }
    const objective: ObjectiveTick = {
      shrineProgress: view.getUint16(offset, true) / 65535,
      shrineTeam: view.getInt8(offset + 2),
      shrineActive: view.getUint8(offset + 3) !== 0,
      shrineRespawnTicks: view.getUint16(offset + 4, true),
      stormRadius: view.getUint16(offset + 6, true) / 1000,
      stormActive: view.getUint8(offset + 8) !== 0,
    };
    offset += 12;

    if (offset + 1 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated projectile count at tick ${t}`);
    }
    const numProj = view.getUint8(offset);
    offset += 1;
    if (offset + numProj * 16 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated projectile block at tick ${t}`);
    }
    const projectiles: ProjectileTick[] = new Array(numProj);
    for (let i = 0; i < numProj; i++) {
      projectiles[i] = {
        x: view.getInt16(offset, true) * invPosScale,
        y: view.getInt16(offset + 2, true) * invPosScale,
        z: view.getInt16(offset + 4, true) * invPosScale,
        vx: view.getInt16(offset + 6, true) * invVelScale,
        vy: view.getInt16(offset + 8, true) * invVelScale,
        radius: view.getUint8(offset + 10) / 100,
        ownerId: view.getUint8(offset + 11),
        elementId: view.getUint8(offset + 12),
        abilityId: view.getUint8(offset + 13),
        flags: view.getUint8(offset + 14),
        idSlot: view.getUint8(offset + 15),
      };
      offset += 16;
    }

    if (offset + 1 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated zone count at tick ${t}`);
    }
    const numZones = view.getUint8(offset);
    offset += 1;
    if (offset + numZones * 12 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated zone block at tick ${t}`);
    }
    const zones: ZoneTick[] = new Array(numZones);
    for (let i = 0; i < numZones; i++) {
      zones[i] = {
        x: view.getInt16(offset, true) * invPosScale,
        y: view.getInt16(offset + 2, true) * invPosScale,
        z: view.getInt16(offset + 4, true) * invPosScale,
        radius: view.getUint8(offset + 6) / 50,
        height: view.getUint8(offset + 7) / 50,
        kind: view.getUint8(offset + 8),
        elementId: view.getUint8(offset + 9),
        ownerTeam: view.getUint8(offset + 10),
        ttlTicks: view.getUint8(offset + 11),
      };
      offset += 12;
    }

    if (offset + 1 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated dynamic pillar count at tick ${t}`);
    }
    const numPillars = view.getUint8(offset);
    offset += 1;
    if (offset + numPillars * 12 > payload.byteLength) {
      throw new KxrDecodeError(`Truncated dynamic pillar block at tick ${t}`);
    }
    const dynPillars: DynPillarTick[] = new Array(numPillars);
    for (let i = 0; i < numPillars; i++) {
      dynPillars[i] = {
        x: view.getInt16(offset, true) * invPosScale,
        y: view.getInt16(offset + 2, true) * invPosScale,
        z: view.getInt16(offset + 4, true) * invPosScale,
        radius: view.getUint8(offset + 6) / 100,
        height: view.getUint8(offset + 7) / 100,
        hpPct: view.getUint8(offset + 8) / 255,
        ownerTeam: view.getUint8(offset + 9),
        ttlTicks: view.getUint8(offset + 10),
        slotId: view.getUint8(offset + 11),
      };
      offset += 12;
    }

    let ai: AiTelemetryTick[] | undefined;
    if (hasAiTelemetry) {
      if (offset + maxFighters * 12 > payload.byteLength) {
        throw new KxrDecodeError(`Truncated AI telemetry block at tick ${t}`);
      }
      ai = new Array(maxFighters);
      for (let f = 0; f < maxFighters; f++) {
        ai[f] = {
          winProb: view.getUint16(offset, true) / 65535,
          entropy: view.getUint16(offset + 2, true) / 1000,
          attnTargetIds: [
            view.getUint8(offset + 4),
            view.getUint8(offset + 5),
            view.getUint8(offset + 6),
            view.getUint8(offset + 7),
          ],
          attnWeights: [
            view.getUint8(offset + 8) / 255,
            view.getUint8(offset + 9) / 255,
            view.getUint8(offset + 10) / 255,
            view.getUint8(offset + 11) / 255,
          ],
        };
        offset += 12;
      }
    }

    frames[t] = {
      tick: t,
      fighters,
      objective,
      projectiles,
      zones,
      dynPillars,
      ai,
    };
  }

  const tickHz = header.tick_hz > 0 ? header.tick_hz : 20;
  return {
    name,
    byteLength: bytes.byteLength,
    header,
    hasAiTelemetry,
    maxFighters,
    posScale,
    velScale,
    frames,
    durationSec: totalTicks > 1 ? (totalTicks - 1) / tickHz : 0,
  };
}
