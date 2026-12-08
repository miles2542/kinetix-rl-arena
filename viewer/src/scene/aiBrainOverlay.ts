import * as THREE from 'three/webgpu';
import { MAX_FIGHTERS, STATE_FLAGS } from '../replay/constants';
import type { ArenaHeader, InterpolatedState } from '../replay/types';
import { PALETTE, simToWorld } from './theme';

export interface AiBrainOverlay {
  group: THREE.Group;
  update: (state: InterpolatedState, arena: ArenaHeader, visible: boolean) => void;
  dispose: () => void;
}

const ARC_SEGMENTS = 16;

function resolveTokenPosition(
  tokenId: number,
  state: InterpolatedState,
  arena: ArenaHeader,
  out: THREE.Vector3
): boolean {
  if (tokenId === 255) return false;
  if (tokenId <= 3) {
    const f = state.fighters[tokenId];
    if (!f || (f.stateFlags & STATE_FLAGS.ACTIVE) === 0) return false;
    simToWorld(f.x, f.y, f.z + 1.1, out);
    return true;
  }
  if (tokenId >= 4 && tokenId <= 35) {
    const slot = tokenId - 4;
    const p = state.projectiles.find((pr) => pr.idSlot === slot);
    if (!p) return false;
    simToWorld(p.x, p.y, Math.max(0.6, p.z), out);
    return true;
  }
  if (tokenId >= 36 && tokenId <= 51) {
    const idx = tokenId - 36;
    const z = state.zones[idx];
    if (!z) return false;
    simToWorld(z.x, z.y, z.z + 0.5, out);
    return true;
  }
  if (tokenId >= 52 && tokenId <= 55) {
    const m = arena.monoliths[tokenId - 52];
    if (!m) return false;
    simToWorld(m.x, m.y, m.h * 0.65, out);
    return true;
  }
  if (tokenId >= 56 && tokenId <= 67) {
    const slot = tokenId - 52;
    const dp = state.dynPillars.find((d) => d.slotId === slot);
    if (!dp) return false;
    simToWorld(dp.x, dp.y, dp.z + dp.height * 0.7, out);
    return true;
  }
  if (tokenId === 68) {
    simToWorld(arena.shrine.x, arena.shrine.y, 1.6, out);
    return true;
  }
  return false;
}

function tokenAccentHex(tokenId: number): number {
  if (tokenId <= 3) return 0xf43f5e; // Enemy fighter
  if (tokenId <= 35) return 0xfb923c; // Projectile threat
  if (tokenId <= 51) return 0xc084fc; // Active zone
  if (tokenId <= 67) return 0x4ade80; // Pillar/Cover
  return 0x38e8ff; // Central Shrine
}

export function createAiBrainOverlay(): AiBrainOverlay {
  const group = new THREE.Group();
  group.visible = false;

  // 4 fighters * 4 attention arcs = 16 arched lines + 16 target beacons
  const attnRays: { line: THREE.Line; mat: THREE.LineBasicMaterial; beacon: THREE.Mesh; beaconMat: THREE.MeshBasicNodeMaterial }[] = [];
  const beaconGeo = new THREE.OctahedronGeometry(0.16, 0);

  for (let i = 0; i < MAX_FIGHTERS * 4; i++) {
    const positions = new Float32Array((ARC_SEGMENTS + 1) * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.LineBasicMaterial({
      color: 0x38e8ff,
      transparent: true,
      opacity: 0.75,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const line = new THREE.Line(geo, mat);
    line.visible = false;
    line.frustumCulled = false;

    const beaconMat = new THREE.MeshBasicNodeMaterial({
      color: 0x38e8ff,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    const beacon = new THREE.Mesh(beaconGeo, beaconMat);
    beacon.visible = false;

    group.add(line, beacon);
    attnRays.push({ line, mat, beacon, beaconMat });
  }

  // Sightline LoS indicators between active fighter pairs (up to 6 pairs)
  const losPairs: { line: THREE.Line; mat: THREE.LineBasicMaterial }[] = [];
  for (let i = 0; i < 6; i++) {
    const positions = new Float32Array(6);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.LineBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.4,
      depthWrite: false,
    });
    const line = new THREE.Line(geo, mat);
    line.visible = false;
    line.frustumCulled = false;
    group.add(line);
    losPairs.push({ line, mat });
  }

  // Translucent FoW vision sector cones on ground for each active fighter
  const visionCones: THREE.Mesh[] = [];
  const coneGeo = new THREE.CircleGeometry(7.2, 24, -Math.PI / 3, (Math.PI * 2) / 3);
  coneGeo.rotateX(-Math.PI / 2);
  for (let f = 0; f < MAX_FIGHTERS; f++) {
    const coneMat = new THREE.MeshBasicNodeMaterial({
      color: f < 2 ? PALETTE.team0 : PALETTE.team1,
      transparent: true,
      opacity: 0.085,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.visible = false;
    group.add(cone);
    visionCones.push(cone);
  }

  const srcPos = new THREE.Vector3();
  const dstPos = new THREE.Vector3();

  const update = (state: InterpolatedState, arena: ArenaHeader, visible: boolean) => {
    group.visible = visible;
    if (!visible) return;

    // 1. Attention rays
    for (let f = 0; f < MAX_FIGHTERS; f++) {
      const fighter = state.fighters[f];
      const ai = state.ai?.[f];
      const isAlive =
        fighter &&
        (fighter.stateFlags & STATE_FLAGS.ACTIVE) !== 0 &&
        (fighter.stateFlags & STATE_FLAGS.ALIVE) !== 0;

      // Vision cone
      const cone = visionCones[f];
      cone.visible = Boolean(isAlive);
      if (isAlive) {
        simToWorld(fighter.x, fighter.y, fighter.z + 0.06, srcPos);
        cone.position.copy(srcPos);
        cone.rotation.y = fighter.aim;
      }

      if (isAlive) {
        simToWorld(fighter.x, fighter.y, fighter.z + 1.25, srcPos);
      }

      for (let k = 0; k < 4; k++) {
        const ray = attnRays[f * 4 + k];
        if (!isAlive || !ai) {
          ray.line.visible = false;
          ray.beacon.visible = false;
          continue;
        }
        const targetId = ai.attnTargetIds[k];
        const weight = ai.attnWeights[k];
        if (weight < 0.06 || !resolveTokenPosition(targetId, state, arena, dstPos)) {
          ray.line.visible = false;
          ray.beacon.visible = false;
          continue;
        }

        const posAttr = ray.line.geometry.getAttribute('position') as THREE.BufferAttribute;
        const arr = posAttr.array as Float32Array;
        const dist = srcPos.distanceTo(dstPos);
        const arcHeight = Math.min(3.4, 0.8 + dist * 0.22);

        for (let s = 0; s <= ARC_SEGMENTS; s++) {
          const u = s / ARC_SEGMENTS;
          const x = srcPos.x + (dstPos.x - srcPos.x) * u;
          const z = srcPos.z + (dstPos.z - srcPos.z) * u;
          const y = srcPos.y + (dstPos.y - srcPos.y) * u + Math.sin(u * Math.PI) * arcHeight;
          arr[s * 3] = x;
          arr[s * 3 + 1] = y;
          arr[s * 3 + 2] = z;
        }
        posAttr.needsUpdate = true;

        const hex = tokenAccentHex(targetId);
        ray.mat.color.setHex(hex);
        ray.mat.opacity = Math.min(0.95, 0.25 + weight * 0.85);
        ray.line.visible = true;

        ray.beaconMat.color.setHex(hex);
        ray.beaconMat.opacity = Math.min(0.95, 0.35 + weight * 0.7);
        ray.beacon.position.copy(dstPos);
        ray.beacon.scale.setScalar(0.65 + weight * 0.9);
        ray.beacon.rotation.y = state.timeSec * 3.0 + k;
        ray.beacon.visible = true;
      }
    }

    // 2. Pairwise LoS sightlines
    let pairIdx = 0;
    for (let i = 0; i < MAX_FIGHTERS; i++) {
      const a = state.fighters[i];
      if (!a || (a.stateFlags & STATE_FLAGS.ACTIVE) === 0 || (a.stateFlags & STATE_FLAGS.ALIVE) === 0) continue;
      for (let j = i + 1; j < MAX_FIGHTERS; j++) {
        const b = state.fighters[j];
        if (!b || (b.stateFlags & STATE_FLAGS.ACTIVE) === 0 || (b.stateFlags & STATE_FLAGS.ALIVE) === 0) continue;
        if (pairIdx >= losPairs.length) break;

        const hasLos = ((a.losMask >> j) & 1) !== 0;
        const pair = losPairs[pairIdx++];
        simToWorld(a.x, a.y, a.z + 0.95, srcPos);
        simToWorld(b.x, b.y, b.z + 0.95, dstPos);

        const posAttr = pair.line.geometry.getAttribute('position') as THREE.BufferAttribute;
        const arr = posAttr.array as Float32Array;
        arr[0] = srcPos.x;
        arr[1] = srcPos.y;
        arr[2] = srcPos.z;
        arr[3] = dstPos.x;
        arr[4] = dstPos.y;
        arr[5] = dstPos.z;
        posAttr.needsUpdate = true;

        pair.mat.color.setHex(hasLos ? 0x34d399 : 0xef4444);
        pair.mat.opacity = hasLos ? 0.36 : 0.65;
        pair.line.visible = true;
      }
    }
    for (let p = pairIdx; p < losPairs.length; p++) {
      losPairs[p].line.visible = false;
    }
  };

  const dispose = () => {
    group.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line) {
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  };

  return { group, update, dispose };
}
