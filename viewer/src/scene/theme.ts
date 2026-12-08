import * as THREE from 'three/webgpu';
import { ELEMENTS, ELEMENT_AVATAR, elementMaskToList } from '../replay/constants';

export const PALETTE = {
  chasmBg: 0x090c14,
  obsidianFloor: 0x141926,
  basaltStone: 0x1a2234,
  basaltTrim: 0x263147,
  metallicGold: 0xc9a84c,
  shrineNeutral: 0x38e8ff,
  team0: 0xff7a3d,
  team1: 0x38bdf8,
  stormCore: 0xff3b1f,
};

/**
 * Right-handed simulator (x, y, z-up) -> Three.js (x, y-up, -y_sim) mapping.
 */
export function simToWorld(x: number, y: number, z = 0, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set(x, z, -y);
}

/**
 * Simulator aim angle (0 = +X, pi/2 = +Y_sim) -> Three.js Y-axis rotation
 * where local +X faces aim direction.
 */
export function simAimToWorldYaw(aimRad: number): number {
  return aimRad;
}

export function getElementColor(index: number): THREE.Color {
  const el = ELEMENTS[index % ELEMENTS.length] ?? ELEMENTS[0];
  return new THREE.Color(el.hex);
}

export function getElementEmissive(index: number): THREE.Color {
  const el = ELEMENTS[index % ELEMENTS.length] ?? ELEMENTS[0];
  return new THREE.Color(el.emissiveHex);
}

/**
 * Computes a harmonic blended primary color for any 1..4 element_mask.
 * For 4-element Avatar, returns luminous prismatic pearl-cyan (accented by cycling crystals).
 */
export function getLoadoutPrimaryColor(mask: number): THREE.Color {
  if ((mask & ELEMENT_AVATAR) === ELEMENT_AVATAR) {
    return new THREE.Color('#a5f3fc');
  }
  const list = elementMaskToList(mask);
  if (list.length === 0) return new THREE.Color('#94a3b8');
  const acc = new THREE.Color(0, 0, 0);
  for (const el of list) {
    const c = new THREE.Color(el.hex);
    acc.r += c.r;
    acc.g += c.g;
    acc.b += c.b;
  }
  acc.multiplyScalar(1 / list.length);
  return acc;
}

/**
 * Hue-balanced bloom emission multiplier: warm orange/gold needs slightly higher
 * HDR luminance than cyan to read with equal crisp bloom under ACESFilmic.
 */
export function getElementBloomBoost(index: number): number {
  switch (index) {
    case 0:
      return 2.35; // Fire
    case 1:
      return 1.75; // Water
    case 2:
      return 1.95; // Earth
    case 3:
      return 2.05; // Air
    default:
      return 1.8;
  }
}
