export type EventType =
  | 'cast_start'
  | 'cast_release'
  | 'feint_cancel'
  | 'dash'
  | 'guard_block'
  | 'hit'
  | 'reaction'
  | 'pillar_spawn'
  | 'pillar_break'
  | 'shrine_capture'
  | 'ko';

export interface ArenaMonolith {
  x: number;
  y: number;
  r: number;
  h: number;
}

export interface ArenaPlinth {
  x: number;
  y: number;
  top_r: number;
  ramp_r: number;
  h: number;
}

export interface ArenaShrine {
  x: number;
  y: number;
  r: number;
}

export interface ArenaHeader {
  radius: number;
  monoliths: ArenaMonolith[];
  plinths: ArenaPlinth[];
  shrine: ArenaShrine;
}

export interface FighterHeader {
  slot: number;
  team: number;
  active: boolean;
  element_mask: number;
  loadout_name: string;
  policy_id: string;
  policy_elo: number;
}

export interface ReplayEvent {
  tick: number;
  type: EventType;
  src: number;
  dst: number;
  ability_id: number;
  reaction_id: number;
  value: number;
  x: number;
  y: number;
  z: number;
}

export interface DramaMetrics {
  peak_winprob_swing: number;
  comeback_hp_deficit: number;
  reaction_combo_count: number;
  feint_bait_count: number;
  overtime_ticks: number;
  composite_drama_score: number;
}

export interface KxrHeader {
  schema_version: number;
  tick_hz: number;
  total_ticks: number;
  arena_id: number;
  balance_mode: 'competitive' | 'unbound_avatar' | string;
  winner_team: number;
  win_reason: string;
  seed: number;
  arena: ArenaHeader;
  fighters: FighterHeader[];
  events: ReplayEvent[];
  drama_metrics?: DramaMetrics;
}

export interface FighterTick {
  slot: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  aim: number; // radians [0, 2*pi)
  hp: number;
  maxHp: number;
  energy: number;
  stateFlags: number;
  actionVerb: number;
  castAbility: number;
  castProgress: number; // 0..1
  statusBits: number;
  losMask: number;
  dashCdTicks: number;
  guardCdTicks: number;
  elemCdMaxPct: number; // 0..1
}

export interface ObjectiveTick {
  shrineProgress: number; // 0..1
  shrineTeam: number; // -1, 0, 1
  shrineActive: boolean;
  shrineRespawnTicks: number;
  stormRadius: number;
  stormActive: boolean;
}

export interface ProjectileTick {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  radius: number;
  ownerId: number;
  elementId: number;
  abilityId: number;
  flags: number;
  idSlot: number;
}

export interface ZoneTick {
  x: number;
  y: number;
  z: number;
  radius: number;
  height: number;
  kind: number;
  elementId: number;
  ownerTeam: number;
  ttlTicks: number;
}

export interface DynPillarTick {
  x: number;
  y: number;
  z: number;
  radius: number;
  height: number;
  hpPct: number; // 0..1
  ownerTeam: number;
  ttlTicks: number;
  slotId: number;
}

export interface AiTelemetryTick {
  winProb: number; // 0..1
  entropy: number;
  attnTargetIds: [number, number, number, number];
  attnWeights: [number, number, number, number]; // 0..1
}

export interface KxrFrame {
  tick: number;
  fighters: FighterTick[];
  objective: ObjectiveTick;
  projectiles: ProjectileTick[];
  zones: ZoneTick[];
  dynPillars: DynPillarTick[];
  ai?: AiTelemetryTick[];
}

export interface KxrReplay {
  name: string;
  byteLength: number;
  header: KxrHeader;
  hasAiTelemetry: boolean;
  maxFighters: number;
  posScale: number;
  velScale: number;
  frames: KxrFrame[];
  durationSec: number;
}

export interface InterpolatedState {
  timeSec: number;
  tickFloat: number;
  tickIndex: number;
  alpha: number;
  fighters: FighterTick[];
  objective: ObjectiveTick;
  projectiles: ProjectileTick[];
  zones: ZoneTick[];
  dynPillars: DynPillarTick[];
  ai?: AiTelemetryTick[];
}
