import type {
  AiTelemetryTick,
  DynPillarTick,
  FighterTick,
  InterpolatedState,
  KxrReplay,
  ObjectiveTick,
  ProjectileTick,
  ZoneTick,
} from './types';

const TWO_PI = Math.PI * 2;

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function slerpAngle(a: number, b: number, t: number): number {
  let diff = ((b - a + Math.PI) % TWO_PI) - Math.PI;
  if (diff < -Math.PI) diff += TWO_PI;
  const res = (a + diff * t) % TWO_PI;
  return res < 0 ? res + TWO_PI : res;
}

export function interpolateReplay(replay: KxrReplay, timeSec: number): InterpolatedState {
  const { frames, header } = replay;
  if (frames.length === 0) {
    return {
      timeSec: 0,
      tickFloat: 0,
      tickIndex: 0,
      alpha: 0,
      fighters: [],
      objective: {
        shrineProgress: 0,
        shrineTeam: -1,
        shrineActive: false,
        shrineRespawnTicks: 0,
        stormRadius: header.arena?.radius ?? 16,
        stormActive: false,
      },
      projectiles: [],
      zones: [],
      dynPillars: [],
    };
  }
  const tickHz = header.tick_hz > 0 ? header.tick_hz : 20;
  const maxIdx = Math.max(0, frames.length - 1);
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;
  const clampedTime = Math.max(0, Math.min(safeTime, replay.durationSec));
  const tickFloat = clampedTime * tickHz;
  const i0 = Math.min(Math.floor(tickFloat), maxIdx);
  const i1 = Math.min(i0 + 1, maxIdx);
  const alpha = i0 === i1 ? 0 : tickFloat - i0;

  const f0 = frames[i0];
  const f1 = frames[i1];

  const fighters: FighterTick[] = f0.fighters.map((a, idx) => {
    const b = f1.fighters[idx] ?? a;
    // Avoid interpolating across sudden respawn/teleport jumps > 6m in 50ms
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const snap = dx * dx + dy * dy > 36;
    const t = snap ? (alpha >= 0.5 ? 1 : 0) : alpha;
    return {
      slot: a.slot,
      x: lerp(a.x, b.x, t),
      y: lerp(a.y, b.y, t),
      z: lerp(a.z, b.z, t),
      vx: lerp(a.vx, b.vx, t),
      vy: lerp(a.vy, b.vy, t),
      vz: lerp(a.vz, b.vz, t),
      aim: slerpAngle(a.aim, b.aim, alpha),
      hp: lerp(a.hp, b.hp, alpha),
      maxHp: lerp(a.maxHp, b.maxHp, alpha),
      energy: lerp(a.energy, b.energy, alpha),
      stateFlags: alpha < 0.5 ? a.stateFlags : b.stateFlags,
      actionVerb: alpha < 0.5 ? a.actionVerb : b.actionVerb,
      castAbility: alpha < 0.5 ? a.castAbility : b.castAbility,
      castProgress:
        a.castAbility === b.castAbility
          ? lerp(a.castProgress, b.castProgress, alpha)
          : alpha < 0.5
            ? a.castProgress
            : b.castProgress,
      statusBits: alpha < 0.5 ? a.statusBits : b.statusBits,
      losMask: alpha < 0.5 ? a.losMask : b.losMask,
      dashCdTicks: Math.round(lerp(a.dashCdTicks, b.dashCdTicks, alpha)),
      guardCdTicks: Math.round(lerp(a.guardCdTicks, b.guardCdTicks, alpha)),
      elemCdMaxPct: lerp(a.elemCdMaxPct, b.elemCdMaxPct, alpha),
    };
  });

  const objective: ObjectiveTick = {
    shrineProgress: lerp(f0.objective.shrineProgress, f1.objective.shrineProgress, alpha),
    shrineTeam: alpha < 0.5 ? f0.objective.shrineTeam : f1.objective.shrineTeam,
    shrineActive: alpha < 0.5 ? f0.objective.shrineActive : f1.objective.shrineActive,
    shrineRespawnTicks: Math.round(lerp(f0.objective.shrineRespawnTicks, f1.objective.shrineRespawnTicks, alpha)),
    stormRadius: lerp(f0.objective.stormRadius, f1.objective.stormRadius, alpha),
    stormActive: f0.objective.stormActive || f1.objective.stormActive,
  };

  // Match projectiles by idSlot for smooth 60/120fps motion
  const nextProjBySlot = new Map<number, ProjectileTick>();
  for (const p of f1.projectiles) {
    nextProjBySlot.set(p.idSlot, p);
  }
  const dt = 1 / tickHz;
  const projectiles: ProjectileTick[] = f0.projectiles.map((a) => {
    const b = nextProjBySlot.get(a.idSlot);
    if (
      b &&
      b.ownerId === a.ownerId &&
      b.abilityId === a.abilityId &&
      (b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) < 25
    ) {
      return {
        ...a,
        x: lerp(a.x, b.x, alpha),
        y: lerp(a.y, b.y, alpha),
        z: lerp(a.z, b.z, alpha),
        vx: lerp(a.vx, b.vx, alpha),
        vy: lerp(a.vy, b.vy, alpha),
        radius: lerp(a.radius, b.radius, alpha),
      };
    }
    // Extrapolate smoothly on final tick before impact/despawn
    return {
      ...a,
      x: a.x + a.vx * dt * alpha,
      y: a.y + a.vy * dt * alpha,
    };
  });

  // Zones: interpolate radius/height for matching kind + near position
  const zones: ZoneTick[] = f0.zones.map((a) => {
    const match = f1.zones.find(
      (b) => b.kind === a.kind && b.ownerTeam === a.ownerTeam && Math.hypot(b.x - a.x, b.y - a.y) < 1.5
    );
    if (!match) return a;
    return {
      ...a,
      x: lerp(a.x, match.x, alpha),
      y: lerp(a.y, match.y, alpha),
      z: lerp(a.z, match.z, alpha),
      radius: lerp(a.radius, match.radius, alpha),
      height: lerp(a.height, match.height, alpha),
    };
  });

  // Dynamic pillars: match by slotId for smooth rise and HP fracture updates
  const nextPillarBySlot = new Map<number, DynPillarTick>();
  for (const p of f1.dynPillars) {
    nextPillarBySlot.set(p.slotId, p);
  }
  const dynPillars: DynPillarTick[] = f0.dynPillars.map((a) => {
    const b = nextPillarBySlot.get(a.slotId);
    if (!b) return a;
    return {
      ...a,
      x: lerp(a.x, b.x, alpha),
      y: lerp(a.y, b.y, alpha),
      z: lerp(a.z, b.z, alpha),
      height: lerp(a.height, b.height, alpha),
      hpPct: lerp(a.hpPct, b.hpPct, alpha),
    };
  });

  let ai: AiTelemetryTick[] | undefined;
  if (f0.ai && f1.ai) {
    ai = f0.ai.map((a, idx) => {
      const b = f1.ai?.[idx] ?? a;
      return {
        winProb: lerp(a.winProb, b.winProb, alpha),
        entropy: lerp(a.entropy, b.entropy, alpha),
        attnTargetIds: alpha < 0.5 ? a.attnTargetIds : b.attnTargetIds,
        attnWeights: [
          lerp(a.attnWeights[0], b.attnWeights[0], alpha),
          lerp(a.attnWeights[1], b.attnWeights[1], alpha),
          lerp(a.attnWeights[2], b.attnWeights[2], alpha),
          lerp(a.attnWeights[3], b.attnWeights[3], alpha),
        ],
      };
    });
  } else {
    ai = f0.ai;
  }

  return {
    timeSec: clampedTime,
    tickFloat,
    tickIndex: i0,
    alpha,
    fighters,
    objective,
    projectiles,
    zones,
    dynPillars,
    ai,
  };
}
