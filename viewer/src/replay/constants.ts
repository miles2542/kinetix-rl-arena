export const KXR_MAGIC = 'KXR1';
export const MAX_FIGHTERS = 4;
export const MAX_PROJECTILES = 32;
export const MAX_ZONES = 16;
export const MAX_PILLARS = 16;

export const ELEMENT_FIRE = 0x01;
export const ELEMENT_WATER = 0x02;
export const ELEMENT_EARTH = 0x04;
export const ELEMENT_AIR = 0x08;
export const ELEMENT_AVATAR = 0x0f;

export interface ElementMeta {
  bit: number;
  index: number;
  name: string;
  short: string;
  hex: string;
  emissiveHex: string;
  secondaryHex: string;
}

export const ELEMENTS: readonly ElementMeta[] = [
  {
    bit: ELEMENT_FIRE,
    index: 0,
    name: 'Fire',
    short: 'FIR',
    hex: '#ff6b2b',
    emissiveHex: '#ff8a3d',
    secondaryHex: '#ff3b1f',
  },
  {
    bit: ELEMENT_WATER,
    index: 1,
    name: 'Water',
    short: 'WAT',
    hex: '#22d3ee',
    emissiveHex: '#38e8ff',
    secondaryHex: '#0284c7',
  },
  {
    bit: ELEMENT_EARTH,
    index: 2,
    name: 'Earth',
    short: 'EAR',
    hex: '#4ade80',
    emissiveHex: '#d4af37',
    secondaryHex: '#22c55e',
  },
  {
    bit: ELEMENT_AIR,
    index: 3,
    name: 'Air',
    short: 'AIR',
    hex: '#c4b5fd',
    emissiveHex: '#e2d9ff',
    secondaryHex: '#8b5cf6',
  },
] as const;

export const VERB_NAMES: Record<number, string> = {
  0: 'IDLE',
  1: 'PRIMARY',
  2: 'DASH',
  3: 'GUARD / CANCEL',
  4: 'Fireball',
  5: 'Flame Sweep',
  6: 'Inferno Drop',
  7: 'Frost Lance',
  8: 'Tidal Surge',
  9: 'Mist Prison',
  10: 'Stone Shard',
  11: 'Earthen Pillar',
  12: 'Seismic Slam',
  13: 'Gale Crescent',
  14: 'Updraft Vortex',
  15: 'Tempest Gust',
};

export const REACTION_META: Record<
  number,
  { id: number; key: string; label: string; color: string; elements: [number, number] }
> = {
  1: { id: 1, key: 'STEAM_VEIL', label: 'STEAM VEIL', color: '#cbd5e1', elements: [0, 1] },
  2: { id: 2, key: 'MAGMA_FRACTURE', label: 'MAGMA FRACTURE', color: '#f97316', elements: [0, 2] },
  3: { id: 3, key: 'FIRESTORM', label: 'FIRESTORM', color: '#fb923c', elements: [0, 3] },
  4: { id: 4, key: 'SHATTER', label: 'SHATTER', color: '#38bdf8', elements: [1, 2] },
  5: { id: 5, key: 'SQUALL', label: 'SQUALL', color: '#a5b4fc', elements: [1, 3] },
  6: { id: 6, key: 'DUST_DEVIL', label: 'DUST DEVIL', color: '#eab308', elements: [2, 3] },
};

export const ZONE_KINDS = {
  FIRE_TRAIL: 1,
  MIST: 2,
  STEAM: 3,
  MOLTEN: 4,
  VORTEX: 5,
  DUST_DEVIL: 6,
  INFERNO_TELEGRAPH: 7,
  WATER_WAKE: 8,
} as const;

export const STATE_FLAGS = {
  ACTIVE: 1 << 0,
  ALIVE: 1 << 1,
  GUARDING: 1 << 2,
  DASHING: 1 << 3,
  EMPOWERED: 1 << 4,
  AIRBORNE: 1 << 5,
} as const;

export const STATUS_BITS = {
  IGNITED: 1 << 0,
  WET: 1 << 1,
  CHILLED: 1 << 2,
  STUNNED: 1 << 3,
  ARMORED: 1 << 4,
} as const;

export const DEFAULT_ARENA_GEOMETRY = {
  radius: 16.0,
  monoliths: [
    { x: 7.5, y: 5.5, r: 1.4, h: 3.2 },
    { x: -7.5, y: 5.5, r: 1.4, h: 3.2 },
    { x: 7.5, y: -5.5, r: 1.4, h: 3.2 },
    { x: -7.5, y: -5.5, r: 1.4, h: 3.2 },
  ],
  plinths: [
    { x: 0.0, y: 8.5, top_r: 2.6, ramp_r: 4.2, h: 1.2 },
    { x: 0.0, y: -8.5, top_r: 2.6, ramp_r: 4.2, h: 1.2 },
  ],
  shrine: { x: 0.0, y: 0.0, r: 2.4 },
};

export function elementMaskToList(mask: number): ElementMeta[] {
  return ELEMENTS.filter((e) => (mask & e.bit) !== 0);
}

export function elementMaskToName(mask: number): string {
  if ((mask & 0x0f) === 0x0f) return 'Avatar';
  const names = elementMaskToList(mask).map((e) => e.name);
  return names.length > 0 ? names.join('+') : 'None';
}

export function abilityToElementIndex(abilityId: number, fallbackMask: number): number {
  if (abilityId >= 4 && abilityId <= 6) return 0;
  if (abilityId >= 7 && abilityId <= 9) return 1;
  if (abilityId >= 10 && abilityId <= 12) return 2;
  if (abilityId >= 13 && abilityId <= 15) return 3;
  const list = elementMaskToList(fallbackMask);
  return list.length > 0 ? list[0].index : 0;
}
