import {
  DEFAULT_ARENA_GEOMETRY,
  ELEMENT_AIR,
  ELEMENT_AVATAR,
  ELEMENT_EARTH,
  ELEMENT_FIRE,
  ELEMENT_WATER,
  STATE_FLAGS,
  STATUS_BITS,
  ZONE_KINDS,
  elementMaskToName,
} from './constants';
import { decodeKxr } from './decoder';
import { encodeKxr } from './encoder';
import type {
  AiTelemetryTick,
  DynPillarTick,
  FighterHeader,
  FighterTick,
  KxrFrame,
  KxrHeader,
  KxrReplay,
  ProjectileTick,
  ReplayEvent,
  ZoneTick,
} from './types';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function plinthElevation(x: number, y: number): number {
  let maxZ = 0;
  for (const p of DEFAULT_ARENA_GEOMETRY.plinths) {
    const d = Math.hypot(x - p.x, y - p.y);
    if (d <= p.top_r) {
      maxZ = Math.max(maxZ, p.h);
    } else if (d < p.ramp_r) {
      const t = 1 - (d - p.top_r) / (p.ramp_r - p.top_r);
      maxZ = Math.max(maxZ, p.h * t);
    }
  }
  return maxZ;
}

function segmentIntersectsCircle(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  r: number
): boolean {
  const dx = bx - ax;
  const dy = by - ay;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(ax - cx, ay - cy) < r;
  const t = clamp(((cx - ax) * dx + (cy - ay) * dy) / lenSq, 0, 1);
  const px = ax + dx * t;
  const py = ay + dy * t;
  return (px - cx) * (px - cx) + (py - cy) * (py - cy) < r * r;
}

function computeLosMask(
  fighters: FighterTick[],
  dynPillars: DynPillarTick[],
  zones: ZoneTick[]
): void {
  for (let i = 0; i < fighters.length; i++) {
    const a = fighters[i];
    if ((a.stateFlags & STATE_FLAGS.ACTIVE) === 0) {
      a.losMask = 0;
      continue;
    }
    let mask = 1 << i;
    for (let j = 0; j < fighters.length; j++) {
      if (i === j) continue;
      const b = fighters[j];
      if ((b.stateFlags & STATE_FLAGS.ACTIVE) === 0 || (b.stateFlags & STATE_FLAGS.ALIVE) === 0) {
        continue;
      }
      let blocked = false;
      for (const m of DEFAULT_ARENA_GEOMETRY.monoliths) {
        if (segmentIntersectsCircle(a.x, a.y, b.x, b.y, m.x, m.y, m.r * 0.95)) {
          blocked = true;
          break;
        }
      }
      if (!blocked && Math.max(a.z, b.z) < 0.85) {
        for (const p of dynPillars) {
          if (segmentIntersectsCircle(a.x, a.y, b.x, b.y, p.x, p.y, p.radius)) {
            blocked = true;
            break;
          }
        }
      }
      if (!blocked) {
        for (const z of zones) {
          if (z.kind === ZONE_KINDS.STEAM || z.kind === ZONE_KINDS.MIST) {
            if (segmentIntersectsCircle(a.x, a.y, b.x, b.y, z.x, z.y, z.radius * 0.85)) {
              blocked = true;
              break;
            }
          }
        }
      }
      if (!blocked) {
        mask |= 1 << j;
      }
    }
    a.losMask = mask;
  }
}

function inactiveFighter(slot: number): FighterTick {
  return {
    slot,
    x: 0,
    y: 0,
    z: 0,
    vx: 0,
    vy: 0,
    vz: 0,
    aim: 0,
    hp: 0,
    maxHp: 100,
    energy: 0,
    stateFlags: 0,
    actionVerb: 0,
    castAbility: 0,
    castProgress: 0,
    statusBits: 0,
    losMask: 0,
    dashCdTicks: 0,
    guardCdTicks: 0,
    elemCdMaxPct: 0,
  };
}

interface Waypoint {
  tick: number;
  x: number;
  y: number;
}

function samplePath(wps: Waypoint[], tick: number): { x: number; y: number; vx: number; vy: number } {
  if (tick <= wps[0].tick) return { x: wps[0].x, y: wps[0].y, vx: 0, vy: 0 };
  const last = wps[wps.length - 1];
  if (tick >= last.tick) return { x: last.x, y: last.y, vx: 0, vy: 0 };
  for (let i = 0; i < wps.length - 1; i++) {
    const a = wps[i];
    const b = wps[i + 1];
    if (tick >= a.tick && tick <= b.tick) {
      const span = Math.max(1, b.tick - a.tick);
      const u = (tick - a.tick) / span;
      const s = smoothstep(0, 1, u);
      const x = a.x + (b.x - a.x) * s;
      const y = a.y + (b.y - a.y) * s;
      const ds = 6 * u * (1 - u);
      const dtSec = span / 20;
      return {
        x,
        y,
        vx: ((b.x - a.x) * ds) / dtSec,
        vy: ((b.y - a.y) * ds) / dtSec,
      };
    }
  }
  return { x: last.x, y: last.y, vx: 0, vy: 0 };
}

/**
 * Generates a dramatic 25-second (500 ticks @ 20Hz) synthetic showcase duel
 * encoded into a real KXR1 binary buffer and decoded through `decodeKxr()`.
 *
 * Matchup: Team 0 (Fire+Earth) vs Team 1 (Water+Air)
 * Highlights: Elemental dashes, Earthen Pillar spawn, Air Updraft vault over pillar,
 * Inferno Drop feint-cancel baiting Guard, Steam Veil, Magma Fracture, Shatter,
 * Firestorm, Dust Devil, Central Spirit Shrine capture, Overtime Storm, and KO.
 */
export function buildShowcaseDuelBinary(): Uint8Array {
  const TOTAL_TICKS = 500;
  const f0Mask = ELEMENT_FIRE | ELEMENT_EARTH; // 5
  const f2Mask = ELEMENT_WATER | ELEMENT_AIR; // 10

  const path0: Waypoint[] = [
    { tick: 0, x: -9.5, y: -1.5 },
    { tick: 45, x: -5.2, y: -2.0 },
    { tick: 75, x: -3.2, y: -0.6 },
    { tick: 120, x: -4.8, y: 2.2 },
    { tick: 150, x: -2.2, y: 1.5 }, // Blaze Step dash in after feint bait
    { tick: 205, x: -5.4, y: -2.4 },
    { tick: 255, x: -2.8, y: -3.8 }, // Pillar + Magma Fracture setup
    { tick: 300, x: -1.1, y: -0.9 }, // Shrine spawns -> contest center
    { tick: 350, x: 0.4, y: -0.3 }, // Shrine capture
    { tick: 400, x: 1.8, y: 3.2 }, // Press advantage in Overtime Storm
    { tick: 445, x: -0.8, y: 1.6 },
    { tick: 484, x: 0.6, y: 0.4 },
    { tick: 500, x: 0.6, y: 0.4 },
  ];

  const path2: Waypoint[] = [
    { tick: 0, x: 9.5, y: 1.5 },
    { tick: 45, x: 5.0, y: 2.0 },
    { tick: 75, x: 2.8, y: 0.4 },
    { tick: 98, x: -1.4, y: 0.2 }, // Vaults over Earthen Pillar at (0.5, 0.2)!
    { tick: 125, x: 3.6, y: -1.8 },
    { tick: 160, x: 4.5, y: 1.2 },
    { tick: 205, x: 3.2, y: 3.6 },
    { tick: 255, x: 1.6, y: -2.8 },
    { tick: 300, x: 2.4, y: 1.6 }, // Contesting shrine
    { tick: 345, x: 4.2, y: 4.4 }, // Pushed out by Shatter
    { tick: 400, x: -1.2, y: 6.4 }, // Moves near northern plinth
    { tick: 445, x: 2.8, y: 1.4 }, // Pulled back inside shrinking storm
    { tick: 484, x: 2.6, y: -0.6 },
    { tick: 500, x: 2.6, y: -0.6 },
  ];

  const events: ReplayEvent[] = [
    { tick: 26, type: 'cast_release', src: 0, dst: 2, ability_id: 4, reaction_id: 0, value: 0, x: -7.0, y: -1.8, z: 0.8 },
    { tick: 48, type: 'hit', src: 2, dst: 0, ability_id: 7, reaction_id: 0, value: 11.0, x: -5.0, y: -1.9, z: 0.8 },
    { tick: 68, type: 'pillar_spawn', src: 0, dst: -1, ability_id: 11, reaction_id: 0, value: 1.0, x: 0.5, y: 0.2, z: 0.0 },
    { tick: 78, type: 'cast_release', src: 2, dst: 2, ability_id: 14, reaction_id: 0, value: 0, x: 2.6, y: 0.4, z: 0.2 },
    { tick: 124, type: 'cast_start', src: 0, dst: 2, ability_id: 6, reaction_id: 0, value: 0, x: -4.5, y: 2.0, z: 0.0 },
    { tick: 136, type: 'feint_cancel', src: 0, dst: 2, ability_id: 6, reaction_id: 0, value: 0.5, x: -3.8, y: 1.8, z: 0.0 },
    { tick: 138, type: 'guard_block', src: 2, dst: 0, ability_id: 3, reaction_id: 0, value: 0, x: 3.9, y: -0.9, z: 0.0 },
    { tick: 146, type: 'dash', src: 0, dst: 2, ability_id: 2, reaction_id: 0, value: 0, x: -2.4, y: 1.5, z: 0.0 },
    { tick: 158, type: 'hit', src: 0, dst: 2, ability_id: 10, reaction_id: 0, value: 16.5, x: 4.3, y: 1.1, z: 0.8 },
    { tick: 192, type: 'reaction', src: 0, dst: 2, ability_id: 4, reaction_id: 1, value: 14.0, x: 2.6, y: 2.9, z: 0.6 }, // STEAM VEIL
    { tick: 240, type: 'pillar_spawn', src: 0, dst: -1, ability_id: 11, reaction_id: 0, value: 1.0, x: -0.4, y: -3.2, z: 0.0 },
    { tick: 258, type: 'reaction', src: 0, dst: 2, ability_id: 5, reaction_id: 2, value: 19.5, x: -0.4, y: -3.2, z: 0.4 }, // MAGMA FRACTURE
    { tick: 258, type: 'pillar_break', src: 0, dst: -1, ability_id: 11, reaction_id: 2, value: 0, x: -0.4, y: -3.2, z: 0.4 },
    { tick: 318, type: 'reaction', src: 0, dst: 2, ability_id: 12, reaction_id: 4, value: 21.0, x: 2.6, y: 2.2, z: 0.3 }, // SHATTER
    { tick: 350, type: 'shrine_capture', src: 0, dst: -1, ability_id: 0, reaction_id: 0, value: 12.0, x: 0.0, y: 0.0, z: 0.6 },
    { tick: 378, type: 'reaction', src: 2, dst: 0, ability_id: 15, reaction_id: 3, value: 18.0, x: 1.2, y: 1.4, z: 0.6 }, // FIRESTORM
    { tick: 416, type: 'reaction', src: 2, dst: 0, ability_id: 14, reaction_id: 6, value: 10.0, x: 0.4, y: 3.4, z: 0.5 }, // DUST DEVIL
    { tick: 458, type: 'cast_release', src: 0, dst: 2, ability_id: 6, reaction_id: 0, value: 22.0, x: 2.6, y: 0.4, z: 0.0 },
    { tick: 484, type: 'ko', src: 0, dst: 2, ability_id: 4, reaction_id: 0, value: 24.0, x: 2.6, y: -0.6, z: 0.5 },
  ];

  let hp0 = 100.0;
  let hp2 = 100.0;
  const frames: KxrFrame[] = [];

  for (let t = 0; t < TOTAL_TICKS; t++) {
    const p0 = samplePath(path0, t);
    const p2 = samplePath(path2, t);

    // Elevation + Air Updraft vault arc for Fighter 2 across ticks 78..100
    let z0 = plinthElevation(p0.x, p0.y);
    let vz0 = 0;
    let z2 = plinthElevation(p2.x, p2.y);
    let vz2 = 0;

    if (t >= 78 && t <= 100) {
      const u = (t - 78) / 22;
      const arc = Math.sin(u * Math.PI) * 2.25;
      z2 = Math.max(z2, arc);
      vz2 = Math.cos(u * Math.PI) * 5.8;
    }
    // Seismic Slam micro-hop for Fighter 0 at 316..326
    if (t >= 316 && t <= 326) {
      const u = (t - 316) / 10;
      z0 += Math.sin(u * Math.PI) * 0.75;
      vz0 = Math.cos(u * Math.PI) * 3.0;
    }
    // Knock-up on Fighter 2 from Inferno Drop at 462..474
    if (t >= 462 && t <= 474) {
      const u = (t - 462) / 12;
      z2 += Math.sin(u * Math.PI) * 1.45;
      vz2 = Math.cos(u * Math.PI) * 4.2;
    }

    // Smooth HP story
    if (t === 48) hp0 = Math.max(0, hp0 - 11.0);
    if (t === 158) hp2 = Math.max(0, hp2 - 16.5);
    if (t === 192) hp2 = Math.max(0, hp2 - 14.0);
    if (t === 210) hp0 = Math.max(0, hp0 - 13.5);
    if (t === 258) hp2 = Math.max(0, hp2 - 19.5);
    if (t === 318) hp2 = Math.max(0, hp2 - 21.0);
    if (t === 350) hp0 = Math.min(100, hp0 + 12.0); // Shrine heal
    if (t === 378) hp0 = Math.max(0, hp0 - 18.0);
    if (t === 416) hp0 = Math.max(0, hp0 - 12.0);
    if (t >= 430 && t < 460 && t % 5 === 0) hp0 = Math.max(18, hp0 - 1.2); // Storm chip
    if (t === 464) hp2 = Math.max(0, hp2 - 14.5);
    if (t === 484) hp2 = 0;

    const aim0 = Math.atan2(p2.y - p0.y, p2.x - p0.x);
    const aim2 = Math.atan2(p0.y - p2.y, p0.x - p2.x);

    const alive2 = t < 484;
    let flags0 = STATE_FLAGS.ACTIVE | STATE_FLAGS.ALIVE;
    let flags2 = STATE_FLAGS.ACTIVE | (alive2 ? STATE_FLAGS.ALIVE : 0);

    if (t >= 145 && t <= 152) flags0 |= STATE_FLAGS.DASHING;
    if (t >= 136 && t <= 144) flags2 |= STATE_FLAGS.GUARDING;
    if (t >= 350 && t <= 450) flags0 |= STATE_FLAGS.EMPOWERED;
    if (z0 > 0.25) flags0 |= STATE_FLAGS.AIRBORNE;
    if (z2 > 0.25) flags2 |= STATE_FLAGS.AIRBORNE;
    if (t >= 200 && t <= 207) flags2 |= STATE_FLAGS.DASHING;
    if (t >= 370 && t <= 377) flags0 |= STATE_FLAGS.GUARDING;

    let status0 = 0;
    let status2 = 0;
    if (t >= 48 && t <= 115) status0 |= STATUS_BITS.WET;
    if (t >= 186 && t <= 212) status2 |= STATUS_BITS.WET;
    if (t >= 258 && t <= 310) status2 |= STATUS_BITS.IGNITED;
    if (t >= 306 && t <= 336) status2 |= STATUS_BITS.WET | STATUS_BITS.CHILLED;
    if (t >= 318 && t <= 334) status2 |= STATUS_BITS.STUNNED;
    if (t >= 314 && t <= 338) status0 |= STATUS_BITS.ARMORED;
    if (t >= 378 && t <= 415) status0 |= STATUS_BITS.IGNITED;

    // Cast windups
    let castAb0 = 0;
    let castProg0 = 0;
    let verb0 = 0;
    if (t >= 124 && t <= 135) {
      castAb0 = 6; // Inferno Drop windup -> feint canceled at 136!
      castProg0 = (t - 124) / 18;
      verb0 = 6;
    } else if (t === 136) {
      verb0 = 3; // FEINT_CANCEL
    } else if (t >= 446 && t <= 458) {
      castAb0 = 6;
      castProg0 = (t - 446) / 12;
      verb0 = 6;
    } else if (t >= 312 && t <= 318) {
      castAb0 = 12; // Seismic Slam
      castProg0 = (t - 312) / 6;
      verb0 = 12;
    } else if (t === 26 || t === 188 || t === 476) {
      verb0 = 4;
    }

    let castAb2 = 0;
    let castProg2 = 0;
    let verb2 = 0;
    if (t >= 372 && t <= 378) {
      castAb2 = 15; // Tempest Gust
      castProg2 = (t - 372) / 6;
      verb2 = 15;
    } else if (t >= 178 && t <= 185) {
      castAb2 = 9; // Mist Prison
      castProg2 = (t - 178) / 7;
      verb2 = 9;
    } else if (t === 78) {
      verb2 = 14;
    }

    const fighters: FighterTick[] = [
      {
        slot: 0,
        x: p0.x,
        y: p0.y,
        z: z0,
        vx: p0.vx,
        vy: p0.vy,
        vz: vz0,
        aim: aim0,
        hp: hp0,
        maxHp: 100,
        energy: clamp(65 + Math.sin(t * 0.08) * 24 + (t >= 350 ? 15 : 0), 10, 100),
        stateFlags: flags0,
        actionVerb: verb0,
        castAbility: castAb0,
        castProgress: castProg0,
        statusBits: status0,
        losMask: 0x05,
        dashCdTicks: t >= 146 && t < 196 ? 196 - t : 0,
        guardCdTicks: t >= 370 && t < 425 ? 425 - t : 0,
        elemCdMaxPct: clamp(0.2 + 0.5 * Math.abs(Math.sin(t * 0.04)), 0, 1),
      },
      inactiveFighter(1),
      {
        slot: 2,
        x: p2.x,
        y: p2.y,
        z: z2,
        vx: p2.vx,
        vy: p2.vy,
        vz: vz2,
        aim: aim2,
        hp: hp2,
        maxHp: 100,
        energy: clamp(62 + Math.cos(t * 0.075) * 26, 8, 100),
        stateFlags: flags2,
        actionVerb: verb2,
        castAbility: castAb2,
        castProgress: castProg2,
        statusBits: status2,
        losMask: 0x05,
        dashCdTicks: t >= 200 && t < 250 ? 250 - t : 0,
        guardCdTicks: t >= 136 && t < 196 ? 196 - t : 0,
        elemCdMaxPct: clamp(0.15 + 0.55 * Math.abs(Math.cos(t * 0.045)), 0, 1),
      },
      inactiveFighter(3),
    ];

    // Dynamic Earthen Pillars
    const dynPillars: DynPillarTick[] = [];
    // Pillar 1: spawned at tick 68, lasts until tick 210
    if (t >= 68 && t <= 210) {
      const rise = clamp((t - 68) / 5, 0.15, 1.0);
      dynPillars.push({
        x: 0.5,
        y: 0.2,
        z: 0,
        radius: 0.9,
        height: 1.0 * rise,
        hpPct: t > 165 ? 0.55 : 1.0,
        ownerTeam: 0,
        ttlTicks: 210 - t,
        slotId: 4,
      });
    }
    // Pillar 2: spawned at tick 240, melted by Magma Fracture at tick 258
    if (t >= 240 && t < 258) {
      const rise = clamp((t - 240) / 5, 0.15, 1.0);
      dynPillars.push({
        x: -0.4,
        y: -3.2,
        z: 0,
        radius: 0.9,
        height: 1.0 * rise,
        hpPct: t > 252 ? 0.35 : 1.0,
        ownerTeam: 0,
        ttlTicks: 258 - t,
        slotId: 5,
      });
    }
    // Pillar 3: tactical cover near center during overtime (390..460)
    if (t >= 390 && t <= 460) {
      const rise = clamp((t - 390) / 5, 0.15, 1.0);
      dynPillars.push({
        x: 2.2,
        y: 3.4,
        z: 0,
        radius: 0.9,
        height: 1.0 * rise,
        hpPct: clamp(1 - (t - 390) / 90, 0.25, 1.0),
        ownerTeam: 0,
        ttlTicks: 460 - t,
        slotId: 6,
      });
    }

    // Active Zones
    const zones: ZoneTick[] = [];
    // Updraft Vortex wind column
    if (t >= 78 && t <= 112) {
      zones.push({
        x: 2.4,
        y: 0.4,
        z: 0,
        radius: 1.7,
        height: 2.4,
        kind: ZONE_KINDS.VORTEX,
        elementId: 3,
        ownerTeam: 1,
        ttlTicks: 112 - t,
      });
    }
    // Inferno Drop Telegraph (feint-canceled!)
    if (t >= 124 && t <= 135) {
      zones.push({
        x: 3.6,
        y: -1.4,
        z: 0.05,
        radius: 2.6,
        height: 0.4,
        kind: ZONE_KINDS.INFERNO_TELEGRAPH,
        elementId: 0,
        ownerTeam: 0,
        ttlTicks: 135 - t,
      });
    }
    // Blaze Step Fire Trail
    if (t >= 146 && t <= 176) {
      zones.push({
        x: -3.0,
        y: 1.7,
        z: 0.04,
        radius: 1.5,
        height: 0.5,
        kind: ZONE_KINDS.FIRE_TRAIL,
        elementId: 0,
        ownerTeam: 0,
        ttlTicks: 176 - t,
      });
    }
    // Mist Prison -> detonated into Steam Veil at 192
    if (t >= 182 && t < 192) {
      zones.push({
        x: 2.6,
        y: 2.9,
        z: 0,
        radius: 2.6,
        height: 2.2,
        kind: ZONE_KINDS.MIST,
        elementId: 1,
        ownerTeam: 1,
        ttlTicks: 192 - t,
      });
    }
    if (t >= 192 && t <= 232) {
      zones.push({
        x: 2.6,
        y: 2.9,
        z: 0,
        radius: 2.9,
        height: 2.5,
        kind: ZONE_KINDS.STEAM,
        elementId: 1,
        ownerTeam: 0,
        ttlTicks: 232 - t,
      });
    }
    // Water Wake from Tide Slip
    if (t >= 200 && t <= 228) {
      zones.push({
        x: 3.4,
        y: 3.2,
        z: 0.03,
        radius: 1.4,
        height: 0.3,
        kind: ZONE_KINDS.WATER_WAKE,
        elementId: 1,
        ownerTeam: 1,
        ttlTicks: 228 - t,
      });
    }
    // Magma Fracture Molten Lava Pool
    if (t >= 258 && t <= 326) {
      zones.push({
        x: -0.4,
        y: -3.2,
        z: 0.04,
        radius: 2.4,
        height: 0.45,
        kind: ZONE_KINDS.MOLTEN,
        elementId: 0,
        ownerTeam: 0,
        ttlTicks: 326 - t,
      });
    }
    // Dust Devil moving vortex (416..468)
    if (t >= 416 && t <= 468) {
      const dt = (t - 416) / 20;
      zones.push({
        x: 0.4 + Math.sin(dt * 1.4) * 2.1,
        y: 3.4 - dt * 0.9,
        z: 0,
        radius: 2.0,
        height: 2.6,
        kind: ZONE_KINDS.DUST_DEVIL,
        elementId: 2,
        ownerTeam: 1,
        ttlTicks: 468 - t,
      });
    }
    // Final Inferno Drop Telegraph (real cast!)
    if (t >= 446 && t <= 462) {
      zones.push({
        x: 2.6,
        y: 0.4,
        z: 0.05,
        radius: 2.8,
        height: 0.5,
        kind: ZONE_KINDS.INFERNO_TELEGRAPH,
        elementId: 0,
        ownerTeam: 0,
        ttlTicks: 462 - t,
      });
    }

    // Sparse Projectiles
    const projectiles: ProjectileTick[] = [];
    const addProj = (
      startTick: number,
      endTick: number,
      sx: number,
      sy: number,
      ex: number,
      ey: number,
      z: number,
      radius: number,
      ownerId: number,
      elementId: number,
      abilityId: number,
      idSlot: number
    ) => {
      if (t >= startTick && t <= endTick) {
        const span = Math.max(1, endTick - startTick);
        const u = (t - startTick) / span;
        const dtSec = span / 20;
        projectiles.push({
          x: sx + (ex - sx) * u,
          y: sy + (ey - sy) * u,
          z,
          vx: (ex - sx) / dtSec,
          vy: (ey - sy) / dtSec,
          radius,
          ownerId,
          elementId,
          abilityId,
          flags: 1,
          idSlot,
        });
      }
    };

    // Opening Fireball + Frost Lance exchange
    addProj(26, 44, -7.0, -1.8, 5.1, 1.9, 0.9, 0.45, 0, 0, 4, 0);
    addProj(34, 48, 6.2, 2.0, -5.0, -1.9, 0.9, 0.32, 2, 1, 7, 1);
    // Air Gale Crescent & Earth Stone Shard
    addProj(102, 118, -1.0, 0.2, -4.7, 2.1, 1.1, 0.5, 2, 3, 13, 2);
    addProj(148, 158, -2.0, 1.5, 4.3, 1.1, 0.85, 0.48, 0, 2, 10, 3);
    // Fireball into Mist -> Steam Veil
    addProj(184, 192, -4.4, -0.8, 2.6, 2.9, 0.9, 0.46, 0, 0, 4, 4);
    // Frost Lance -> Wet setup
    addProj(292, 306, 2.4, 1.6, -1.0, -0.8, 0.9, 0.34, 2, 1, 7, 5);
    // Firestorm sweeping wave
    addProj(378, 396, 1.2, 1.4, -3.5, -2.0, 0.95, 0.72, 2, 0, 4, 6);
    // Decisive finishing Fireball
    addProj(472, 484, -0.2, 1.0, 2.6, -0.6, 0.95, 0.52, 0, 0, 4, 7);

    computeLosMask(fighters, dynPillars, zones);

    // Objective: Shrine activates at t=300, captured by Team 0 at t=350
    const shrineActive = t >= 300 && t < 350;
    const shrineProgress = shrineActive ? clamp((t - 308) / 42, 0, 1) : 0;
    const shrineTeam = shrineActive && t >= 308 ? 0 : -1;
    const shrineRespawnTicks = t < 300 ? 300 - t : t >= 350 ? Math.max(0, 750 - t) : 0;

    // Overtime Storm preview kicks in at t=400 (for thrilling 25s showcase)
    const stormActive = t >= 400;
    const stormRadius = stormActive ? 16.0 - ((t - 400) / 100) * 10.5 : 16.0;

    // AI Telemetry (smooth critic win-prob, entropy spikes on feints/reactions, top-4 attention)
    const hpDiff = (hp0 - hp2) / 100;
    const shrineBonus = t >= 350 ? 0.14 : shrineProgress * 0.08;
    const winProb0 = clamp(0.5 + hpDiff * 0.65 + shrineBonus + Math.sin(t * 0.05) * 0.03, 0.04, 0.99);
    const winProb2 = 1.0 - winProb0;

    const feintSpike = t >= 122 && t <= 144 ? 0.45 : 0;
    const shrineSpike = t >= 300 && t <= 350 ? 0.25 : 0;
    const entropy0 = clamp(0.65 + feintSpike + shrineSpike + Math.sin(t * 0.11) * 0.14, 0.12, 1.85);
    const entropy2 = clamp(0.72 + feintSpike * 1.15 + shrineSpike + Math.cos(t * 0.09) * 0.16, 0.12, 1.95);

    const firstProjToken = projectiles.length > 0 ? 4 + projectiles[0].idSlot : 255;
    const firstZoneToken = zones.length > 0 ? 36 : 255;
    const firstPillarToken = dynPillars.length > 0 ? 52 + dynPillars[0].slotId : 52; // 52..55 static monoliths
    const shrineToken = t >= 285 && t <= 360 ? 68 : firstPillarToken;

    const ai: AiTelemetryTick[] = [
      {
        winProb: winProb0,
        entropy: entropy0,
        attnTargetIds: [2, shrineToken, firstProjToken !== 255 ? firstProjToken : 52, firstZoneToken !== 255 ? firstZoneToken : 53],
        attnWeights: [0.68, 0.42, firstProjToken !== 255 ? 0.55 : 0.18, firstZoneToken !== 255 ? 0.36 : 0.12],
      },
      { winProb: 0.5, entropy: 0, attnTargetIds: [255, 255, 255, 255], attnWeights: [0, 0, 0, 0] },
      {
        winProb: winProb2,
        entropy: entropy2,
        attnTargetIds: [0, firstProjToken !== 255 ? firstProjToken : shrineToken, firstZoneToken !== 255 ? firstZoneToken : 54, firstPillarToken],
        attnWeights: [0.72, firstProjToken !== 255 ? 0.62 : 0.38, firstZoneToken !== 255 ? 0.4 : 0.2, 0.28],
      },
      { winProb: 0.5, entropy: 0, attnTargetIds: [255, 255, 255, 255], attnWeights: [0, 0, 0, 0] },
    ];

    frames.push({
      tick: t,
      fighters,
      objective: {
        shrineProgress,
        shrineTeam,
        shrineActive,
        shrineRespawnTicks,
        stormRadius,
        stormActive,
      },
      projectiles,
      zones,
      dynPillars,
      ai,
    });
  }

  const fighterHeaders: FighterHeader[] = [
    {
      slot: 0,
      team: 0,
      active: true,
      element_mask: f0Mask,
      loadout_name: elementMaskToName(f0Mask),
      policy_id: 'league_gen048_fire_earth',
      policy_elo: 1712.4,
    },
    {
      slot: 1,
      team: 0,
      active: false,
      element_mask: 0,
      loadout_name: 'None',
      policy_id: '',
      policy_elo: 1200,
    },
    {
      slot: 2,
      team: 1,
      active: true,
      element_mask: f2Mask,
      loadout_name: elementMaskToName(f2Mask),
      policy_id: 'league_gen048_water_air',
      policy_elo: 1698.8,
    },
    {
      slot: 3,
      team: 1,
      active: false,
      element_mask: 0,
      loadout_name: 'None',
      policy_id: '',
      policy_elo: 1200,
    },
  ];

  const header: KxrHeader = {
    schema_version: 1,
    tick_hz: 20,
    total_ticks: TOTAL_TICKS,
    arena_id: 0,
    balance_mode: 'competitive',
    winner_team: 0,
    win_reason: 'ko',
    seed: 202604,
    arena: DEFAULT_ARENA_GEOMETRY,
    fighters: fighterHeaders,
    events,
    drama_metrics: {
      peak_winprob_swing: 0.64,
      comeback_hp_deficit: 0.31,
      reaction_combo_count: 5,
      feint_bait_count: 1,
      overtime_ticks: 100,
      composite_drama_score: 0.91,
    },
  };

  return encodeKxr(header, frames);
}

/**
 * Generates a 20-second (400 ticks @ 20Hz) Unbound Avatar exhibition replay
 * showcasing the 4-element Avatar's prismatic halo, high-ground plinth control,
 * and multi-element chain combos.
 */
export function buildAvatarExhibitionBinary(): Uint8Array {
  const TOTAL_TICKS = 400;
  const avatarMask = ELEMENT_AVATAR; // 15
  const oppMask = ELEMENT_FIRE | ELEMENT_EARTH; // 5

  const path0: Waypoint[] = [
    { tick: 0, x: -8.5, y: 2.0 },
    { tick: 70, x: -1.5, y: 7.5 }, // Ascends northern high-ground plinth (+1.2m)!
    { tick: 130, x: 0.2, y: 8.4 }, // Commands high ground
    { tick: 185, x: 0.0, y: 1.5 }, // Vaults down onto central Shrine
    { tick: 260, x: -2.4, y: -1.8 },
    { tick: 330, x: 1.2, y: -1.0 },
    { tick: 400, x: 0.0, y: 0.0 },
  ];

  const path2: Waypoint[] = [
    { tick: 0, x: 8.5, y: -2.0 },
    { tick: 70, x: 3.4, y: 3.0 },
    { tick: 130, x: 2.6, y: 4.2 },
    { tick: 185, x: 3.5, y: -1.2 },
    { tick: 260, x: 2.0, y: -4.2 },
    { tick: 330, x: -1.6, y: -5.0 },
    { tick: 400, x: -2.4, y: -5.4 },
  ];

  const events: ReplayEvent[] = [
    { tick: 82, type: 'pillar_spawn', src: 2, dst: -1, ability_id: 11, reaction_id: 0, value: 1.0, x: 1.6, y: 5.2, z: 0 },
    { tick: 118, type: 'reaction', src: 0, dst: 2, ability_id: 4, reaction_id: 2, value: 22.0, x: 1.6, y: 5.2, z: 0.4 },
    { tick: 118, type: 'pillar_break', src: 0, dst: -1, ability_id: 11, reaction_id: 2, value: 0, x: 1.6, y: 5.2, z: 0.4 },
    { tick: 196, type: 'reaction', src: 0, dst: 2, ability_id: 15, reaction_id: 3, value: 24.0, x: 2.2, y: -0.4, z: 0.7 },
    { tick: 274, type: 'reaction', src: 0, dst: 2, ability_id: 12, reaction_id: 4, value: 26.0, x: 1.6, y: -4.0, z: 0.3 },
    { tick: 342, type: 'shrine_capture', src: 0, dst: -1, ability_id: 0, reaction_id: 0, value: 18.0, x: 0, y: 0, z: 0.6 },
    { tick: 378, type: 'ko', src: 0, dst: 2, ability_id: 6, reaction_id: 0, value: 28.0, x: -2.1, y: -5.2, z: 0.4 },
  ];

  let hp0 = 145.0;
  let hp2 = 100.0;
  const frames: KxrFrame[] = [];

  for (let t = 0; t < TOTAL_TICKS; t++) {
    const p0 = samplePath(path0, t);
    const p2 = samplePath(path2, t);
    let z0 = plinthElevation(p0.x, p0.y);
    let vz0 = 0;
    const z2 = plinthElevation(p2.x, p2.y);

    if (t >= 150 && t <= 174) {
      const u = (t - 150) / 24;
      z0 += Math.sin(u * Math.PI) * 1.8;
      vz0 = Math.cos(u * Math.PI) * 5.0;
    }

    if (t === 96) hp0 = Math.max(0, hp0 - 15);
    if (t === 118) hp2 = Math.max(0, hp2 - 22);
    if (t === 196) hp2 = Math.max(0, hp2 - 24);
    if (t === 230) hp0 = Math.max(0, hp0 - 18);
    if (t === 274) hp2 = Math.max(0, hp2 - 26);
    if (t === 342) hp0 = Math.min(145, hp0 + 18);
    if (t === 378) hp2 = 0;

    const aim0 = Math.atan2(p2.y - p0.y, p2.x - p0.x);
    const aim2 = Math.atan2(p0.y - p2.y, p0.x - p2.x);

    const fighters: FighterTick[] = [
      {
        slot: 0,
        x: p0.x,
        y: p0.y,
        z: z0,
        vx: p0.vx,
        vy: p0.vy,
        vz: vz0,
        aim: aim0,
        hp: hp0,
        maxHp: 145,
        energy: clamp(78 + Math.sin(t * 0.09) * 18, 20, 100),
        stateFlags:
          STATE_FLAGS.ACTIVE |
          STATE_FLAGS.ALIVE |
          (t >= 342 ? STATE_FLAGS.EMPOWERED : 0) |
          (z0 > 1.4 ? STATE_FLAGS.AIRBORNE : 0) |
          (t >= 218 && t <= 228 ? STATE_FLAGS.GUARDING : 0),
        actionVerb: t === 118 ? 4 : t === 196 ? 15 : t === 274 ? 12 : 0,
        castAbility: t >= 362 && t <= 376 ? 6 : 0,
        castProgress: t >= 362 && t <= 376 ? (t - 362) / 14 : 0,
        statusBits: t >= 230 && t <= 265 ? STATUS_BITS.IGNITED : 0,
        losMask: 0x05,
        dashCdTicks: 0,
        guardCdTicks: 0,
        elemCdMaxPct: 0.25,
      },
      inactiveFighter(1),
      {
        slot: 2,
        x: p2.x,
        y: p2.y,
        z: z2,
        vx: p2.vx,
        vy: p2.vy,
        vz: 0,
        aim: aim2,
        hp: hp2,
        maxHp: 100,
        energy: clamp(58 + Math.cos(t * 0.08) * 24, 10, 100),
        stateFlags: STATE_FLAGS.ACTIVE | (t < 378 ? STATE_FLAGS.ALIVE : 0),
        actionVerb: t === 82 ? 11 : 0,
        castAbility: 0,
        castProgress: 0,
        statusBits: (t >= 260 && t <= 290 ? STATUS_BITS.WET : 0) | (t >= 274 && t <= 290 ? STATUS_BITS.STUNNED : 0),
        losMask: 0x05,
        dashCdTicks: 0,
        guardCdTicks: 0,
        elemCdMaxPct: 0.45,
      },
      inactiveFighter(3),
    ];

    const dynPillars: DynPillarTick[] = [];
    if (t >= 82 && t < 118) {
      dynPillars.push({
        x: 1.6,
        y: 5.2,
        z: 0,
        radius: 0.9,
        height: 1.0 * clamp((t - 82) / 5, 0.2, 1),
        hpPct: t > 108 ? 0.4 : 1.0,
        ownerTeam: 1,
        ttlTicks: 118 - t,
        slotId: 4,
      });
    }

    const zones: ZoneTick[] = [];
    if (t >= 118 && t <= 180) {
      zones.push({
        x: 1.6,
        y: 5.2,
        z: 0.04,
        radius: 2.5,
        height: 0.45,
        kind: ZONE_KINDS.MOLTEN,
        elementId: 0,
        ownerTeam: 0,
        ttlTicks: 180 - t,
      });
    }
    if (t >= 362 && t <= 378) {
      zones.push({
        x: -2.1,
        y: -5.2,
        z: 0.05,
        radius: 2.8,
        height: 0.5,
        kind: ZONE_KINDS.INFERNO_TELEGRAPH,
        elementId: 0,
        ownerTeam: 0,
        ttlTicks: 378 - t,
      });
    }

    const projectiles: ProjectileTick[] = [];
    if (t >= 106 && t <= 118) {
      const u = (t - 106) / 12;
      projectiles.push({
        x: 0.2 + 1.4 * u,
        y: 8.4 - 3.2 * u,
        z: 2.1 - 1.3 * u, // Fires DOWN from the +1.2m high-ground plinth!
        vx: 2.3,
        vy: -5.3,
        radius: 0.46,
        ownerId: 0,
        elementId: 0,
        abilityId: 4,
        flags: 1,
        idSlot: 0,
      });
    }

    computeLosMask(fighters, dynPillars, zones);

    const shrineActive = t >= 300 && t < 342;
    const winProb0 = clamp(0.58 + (hp0 / 145 - hp2 / 100) * 0.42, 0.1, 0.99);
    const ai: AiTelemetryTick[] = [
      {
        winProb: winProb0,
        entropy: 0.88 + Math.sin(t * 0.07) * 0.2,
        attnTargetIds: [2, shrineActive ? 68 : 52, dynPillars.length > 0 ? 56 : 53, zones.length > 0 ? 36 : 54],
        attnWeights: [0.76, 0.44, 0.34, 0.26],
      },
      { winProb: 0.5, entropy: 0, attnTargetIds: [255, 255, 255, 255], attnWeights: [0, 0, 0, 0] },
      {
        winProb: 1 - winProb0,
        entropy: 0.95 + Math.cos(t * 0.08) * 0.22,
        attnTargetIds: [0, 52, 53, 68],
        attnWeights: [0.82, 0.31, 0.22, 0.19],
      },
      { winProb: 0.5, entropy: 0, attnTargetIds: [255, 255, 255, 255], attnWeights: [0, 0, 0, 0] },
    ];

    frames.push({
      tick: t,
      fighters,
      objective: {
        shrineProgress: shrineActive ? (t - 300) / 42 : 0,
        shrineTeam: shrineActive ? 0 : -1,
        shrineActive,
        shrineRespawnTicks: t < 300 ? 300 - t : 400,
        stormRadius: 16.0,
        stormActive: false,
      },
      projectiles,
      zones,
      dynPillars,
      ai,
    });
  }

  const header: KxrHeader = {
    schema_version: 1,
    tick_hz: 20,
    total_ticks: TOTAL_TICKS,
    arena_id: 0,
    balance_mode: 'unbound_avatar',
    winner_team: 0,
    win_reason: 'ko',
    seed: 9901,
    arena: DEFAULT_ARENA_GEOMETRY,
    fighters: [
      {
        slot: 0,
        team: 0,
        active: true,
        element_mask: avatarMask,
        loadout_name: elementMaskToName(avatarMask),
        policy_id: 'avatar_apex_v3',
        policy_elo: 1894.0,
      },
      { slot: 1, team: 0, active: false, element_mask: 0, loadout_name: 'None', policy_id: '', policy_elo: 1200 },
      {
        slot: 2,
        team: 1,
        active: true,
        element_mask: oppMask,
        loadout_name: elementMaskToName(oppMask),
        policy_id: 'league_gen048_fire_earth',
        policy_elo: 1712.4,
      },
      { slot: 3, team: 1, active: false, element_mask: 0, loadout_name: 'None', policy_id: '', policy_elo: 1200 },
    ],
    events,
    drama_metrics: {
      peak_winprob_swing: 0.42,
      comeback_hp_deficit: 0.12,
      reaction_combo_count: 3,
      feint_bait_count: 0,
      overtime_ticks: 0,
      composite_drama_score: 0.85,
    },
  };

  return encodeKxr(header, frames);
}

export interface BuiltinReplayEntry {
  id: string;
  label: string;
  subtitle: string;
  build: () => KxrReplay;
}

export const BUILTIN_REPLAYS: BuiltinReplayEntry[] = [
  {
    id: 'showcase-duel',
    label: 'Kinetic Duel: Fire+Earth vs Water+Air',
    subtitle: '25s Competitive Showcase • 5 Reactions, Feint Bait, Shrine & Storm',
    build: () => decodeKxr(buildShowcaseDuelBinary(), 'showcase-duel.kxr'),
  },
  {
    id: 'avatar-exhibition',
    label: 'Avatar Exhibition: Avatar vs Fire+Earth',
    subtitle: '20s Unbound Avatar • High-Ground Plinth & 4-Element Combos',
    build: () => decodeKxr(buildAvatarExhibitionBinary(), 'avatar-exhibition.kxr'),
  },
];
