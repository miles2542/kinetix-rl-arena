import { KXR_MAGIC, MAX_FIGHTERS } from './constants';
import type { KxrFrame, KxrHeader } from './types';

const TWO_PI = Math.PI * 2;
const textEncoder = new TextEncoder();

function clampInt16(v: number): number {
  const r = Math.round(v);
  return r < -32768 ? -32768 : r > 32767 ? 32767 : r;
}

function clampUint16(v: number): number {
  const r = Math.round(v);
  return r < 0 ? 0 : r > 65535 ? 65535 : r;
}

function clampUint8(v: number): number {
  const r = Math.round(v);
  return r < 0 ? 0 : r > 255 ? 255 : r;
}

function wrapAngleRad(rad: number): number {
  const m = rad % TWO_PI;
  return m < 0 ? m + TWO_PI : m;
}

/**
 * Wraps raw bytes in a valid RFC 8878 Zstandard frame using Raw_Block chunks
 * (block_type = 0, max 128 KiB per block). Decodes cleanly via `fzstd` and
 * Python `zstandard` without requiring a WASM Zstd encoder in the browser.
 */
export function wrapRawZstdFrame(raw: Uint8Array): Uint8Array {
  const MAX_BLOCK = 128 * 1024;
  const numBlocks = Math.max(1, Math.ceil(raw.byteLength / MAX_BLOCK));
  // Frame header: 4B magic + 1B FHD (Single_Segment=1, FCS_Field_Size=2 -> 4B content size) + 4B FCS = 9B
  const headerSize = 9;
  const out = new Uint8Array(headerSize + raw.byteLength + numBlocks * 3);
  const view = new DataView(out.buffer);

  // Zstd magic number: 0xFD2FB528 little-endian
  view.setUint32(0, 0xfd2fb528, true);
  // Frame_Header_Descriptor: FCS_Flag = 2 (bits 6..7 = 0b10), Single_Segment_Flag = 1 (bit 5 = 1) => 0xA0
  out[4] = 0xa0;
  // Frame_Content_Size (4 bytes little-endian)
  view.setUint32(5, raw.byteLength, true);

  let inOff = 0;
  let outOff = headerSize;

  for (let b = 0; b < numBlocks; b++) {
    const remaining = raw.byteLength - inOff;
    const blockSize = Math.min(MAX_BLOCK, remaining);
    const isLast = b === numBlocks - 1 ? 1 : 0;
    // Block_Header (24-bit LE): Last_Block (bit 0) | Block_Type=0 (bits 1..2) | Block_Size (bits 3..23)
    const blockHeader = (blockSize << 3) | isLast;
    out[outOff] = blockHeader & 0xff;
    out[outOff + 1] = (blockHeader >>> 8) & 0xff;
    out[outOff + 2] = (blockHeader >>> 16) & 0xff;
    outOff += 3;

    if (blockSize > 0) {
      out.set(raw.subarray(inOff, inOff + blockSize), outOff);
      inOff += blockSize;
      outOff += blockSize;
    }
  }

  return out;
}

export interface EncodeKxrOptions {
  posScale?: number;
  velScale?: number;
  maxFighters?: number;
}

export function encodeKxr(
  header: KxrHeader,
  frames: KxrFrame[],
  options: EncodeKxrOptions = {}
): Uint8Array {
  const posScale = options.posScale ?? 1000.0;
  const velScale = options.velScale ?? 500.0;
  const maxFighters = options.maxFighters ?? MAX_FIGHTERS;
  const hasAi = frames.length > 0 && frames[0].ai !== undefined;

  // Compute exact decompressed payload size
  let payloadSize = 16;
  for (let t = 0; t < frames.length; t++) {
    const fr = frames[t];
    payloadSize += maxFighters * 36;
    payloadSize += 12;
    payloadSize += 1 + fr.projectiles.length * 16;
    payloadSize += 1 + fr.zones.length * 12;
    payloadSize += 1 + fr.dynPillars.length * 12;
    if (hasAi) {
      payloadSize += maxFighters * 12;
    }
  }

  const payload = new Uint8Array(payloadSize);
  const view = new DataView(payload.buffer);
  let offset = 0;

  // 16-byte preamble
  view.setUint32(offset, frames.length, true);
  offset += 4;
  view.setUint8(offset, maxFighters);
  offset += 1;
  view.setUint8(offset, hasAi ? 1 : 0);
  offset += 1;
  view.setUint16(offset, 0, true);
  offset += 2;
  view.setFloat32(offset, posScale, true);
  offset += 4;
  view.setFloat32(offset, velScale, true);
  offset += 4;

  for (let t = 0; t < frames.length; t++) {
    const fr = frames[t];

    for (let f = 0; f < maxFighters; f++) {
      const ft = fr.fighters[f];
      if (ft) {
        view.setInt16(offset, clampInt16(ft.x * posScale), true);
        view.setInt16(offset + 2, clampInt16(ft.y * posScale), true);
        view.setInt16(offset + 4, clampInt16(ft.z * posScale), true);
        view.setInt16(offset + 6, clampInt16(ft.vx * velScale), true);
        view.setInt16(offset + 8, clampInt16(ft.vy * velScale), true);
        view.setInt16(offset + 10, clampInt16(ft.vz * velScale), true);
        const aimU16 = Math.round((wrapAngleRad(ft.aim) / TWO_PI) * 65536) & 0xffff;
        view.setUint16(offset + 12, aimU16, true);
        view.setUint16(offset + 14, clampUint16(ft.hp * 10), true);
        view.setUint16(offset + 16, clampUint16(ft.maxHp * 10), true);
        view.setUint16(offset + 18, clampUint16(ft.energy * 10), true);
        view.setUint8(offset + 20, clampUint8(ft.stateFlags));
        view.setUint8(offset + 21, clampUint8(ft.actionVerb));
        view.setUint8(offset + 22, clampUint8(ft.castAbility));
        view.setUint8(offset + 23, clampUint8(ft.castProgress * 255));
        view.setUint8(offset + 24, clampUint8(ft.statusBits));
        view.setUint8(offset + 25, clampUint8(ft.losMask));
        view.setUint8(offset + 26, clampUint8(ft.dashCdTicks));
        view.setUint8(offset + 27, clampUint8(ft.guardCdTicks));
        view.setUint8(offset + 28, clampUint8(ft.elemCdMaxPct * 255));
      }
      offset += 36;
    }

    // Objective (12B)
    const obj = fr.objective;
    view.setUint16(offset, clampUint16(obj.shrineProgress * 65535), true);
    view.setInt8(offset + 2, obj.shrineTeam);
    view.setUint8(offset + 3, obj.shrineActive ? 1 : 0);
    view.setUint16(offset + 4, clampUint16(obj.shrineRespawnTicks), true);
    view.setUint16(offset + 6, clampUint16(obj.stormRadius * 1000), true);
    view.setUint8(offset + 8, obj.stormActive ? 1 : 0);
    offset += 12;

    // Projectiles
    view.setUint8(offset, fr.projectiles.length);
    offset += 1;
    for (let i = 0; i < fr.projectiles.length; i++) {
      const p = fr.projectiles[i];
      view.setInt16(offset, clampInt16(p.x * posScale), true);
      view.setInt16(offset + 2, clampInt16(p.y * posScale), true);
      view.setInt16(offset + 4, clampInt16(p.z * posScale), true);
      view.setInt16(offset + 6, clampInt16(p.vx * velScale), true);
      view.setInt16(offset + 8, clampInt16(p.vy * velScale), true);
      view.setUint8(offset + 10, clampUint8(p.radius * 100));
      view.setUint8(offset + 11, clampUint8(p.ownerId));
      view.setUint8(offset + 12, clampUint8(p.elementId));
      view.setUint8(offset + 13, clampUint8(p.abilityId));
      view.setUint8(offset + 14, clampUint8(p.flags));
      view.setUint8(offset + 15, clampUint8(p.idSlot));
      offset += 16;
    }

    // Zones
    view.setUint8(offset, fr.zones.length);
    offset += 1;
    for (let i = 0; i < fr.zones.length; i++) {
      const z = fr.zones[i];
      view.setInt16(offset, clampInt16(z.x * posScale), true);
      view.setInt16(offset + 2, clampInt16(z.y * posScale), true);
      view.setInt16(offset + 4, clampInt16(z.z * posScale), true);
      view.setUint8(offset + 6, clampUint8(z.radius * 50));
      view.setUint8(offset + 7, clampUint8(z.height * 50));
      view.setUint8(offset + 8, clampUint8(z.kind));
      view.setUint8(offset + 9, clampUint8(z.elementId));
      view.setUint8(offset + 10, clampUint8(z.ownerTeam));
      view.setUint8(offset + 11, clampUint8(z.ttlTicks));
      offset += 12;
    }

    // Dynamic pillars
    view.setUint8(offset, fr.dynPillars.length);
    offset += 1;
    for (let i = 0; i < fr.dynPillars.length; i++) {
      const pl = fr.dynPillars[i];
      view.setInt16(offset, clampInt16(pl.x * posScale), true);
      view.setInt16(offset + 2, clampInt16(pl.y * posScale), true);
      view.setInt16(offset + 4, clampInt16(pl.z * posScale), true);
      view.setUint8(offset + 6, clampUint8(pl.radius * 100));
      view.setUint8(offset + 7, clampUint8(pl.height * 100));
      view.setUint8(offset + 8, clampUint8(pl.hpPct * 255));
      view.setUint8(offset + 9, clampUint8(pl.ownerTeam));
      view.setUint8(offset + 10, clampUint8(pl.ttlTicks));
      view.setUint8(offset + 11, clampUint8(pl.slotId));
      offset += 12;
    }

    // AI telemetry
    if (hasAi) {
      for (let f = 0; f < maxFighters; f++) {
        const ai = fr.ai?.[f];
        if (ai) {
          view.setUint16(offset, clampUint16(ai.winProb * 65535), true);
          view.setUint16(offset + 2, clampUint16(ai.entropy * 1000), true);
          for (let k = 0; k < 4; k++) {
            view.setUint8(offset + 4 + k, clampUint8(ai.attnTargetIds[k] ?? 255));
            view.setUint8(offset + 8 + k, clampUint8((ai.attnWeights[k] ?? 0) * 255));
          }
        } else {
          view.setUint8(offset + 4, 255);
          view.setUint8(offset + 5, 255);
          view.setUint8(offset + 6, 255);
          view.setUint8(offset + 7, 255);
        }
        offset += 12;
      }
    }
  }

  const zstdPayload = wrapRawZstdFrame(payload);
  const normalizedHeader: KxrHeader = {
    ...header,
    total_ticks: frames.length,
  };
  const headerBytes = textEncoder.encode(JSON.stringify(normalizedHeader));

  const out = new Uint8Array(8 + headerBytes.byteLength + zstdPayload.byteLength);
  for (let i = 0; i < 4; i++) {
    out[i] = KXR_MAGIC.charCodeAt(i);
  }
  new DataView(out.buffer).setUint32(4, headerBytes.byteLength, true);
  out.set(headerBytes, 8);
  out.set(zstdPayload, 8 + headerBytes.byteLength);
  return out;
}
