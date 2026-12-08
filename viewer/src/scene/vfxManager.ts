import * as THREE from 'three/webgpu';
import { MAX_PILLARS, MAX_PROJECTILES, MAX_ZONES, REACTION_META, ZONE_KINDS } from '../replay/constants';
import type { DynPillarTick, InterpolatedState, ProjectileTick, ReplayEvent, ZoneTick } from '../replay/types';
import {
  createCloudZoneMaterial,
  createDynPillarMaterial,
  createFresnelEnergyMaterial,
  createMoltenMaterial,
} from './materials';
import { getElementBloomBoost, getElementColor, getElementEmissive, simToWorld } from './theme';

interface PooledProjectile {
  group: THREE.Group;
  core: THREE.Mesh;
  tail: THREE.Mesh;
  ring: THREE.Mesh;
  coreMat: THREE.MeshStandardNodeMaterial;
  tailMat: THREE.MeshBasicNodeMaterial;
}

interface PooledZone {
  group: THREE.Group;
  moltenDisk: THREE.Mesh;
  steamLow: THREE.Mesh;
  steamHigh: THREE.Mesh;
  mistLow: THREE.Mesh;
  mistHigh: THREE.Mesh;
  vortexRings: THREE.Mesh[];
  dustColumn: THREE.Mesh;
  telegraphOuter: THREE.Mesh;
  telegraphInner: THREE.Mesh;
  fireTrail: THREE.Mesh;
  waterWake: THREE.Mesh;
}

interface PooledPillar {
  group: THREE.Group;
  body: THREE.Mesh;
  cap: THREE.Mesh;
  uDamage: { value: number };
  uAccent: { value: THREE.Color };
}

interface PooledBurst {
  group: THREE.Group;
  ring: THREE.Mesh;
  core: THREE.Mesh;
  beam: THREE.Mesh;
  ringMat: THREE.MeshBasicNodeMaterial;
  coreMat: THREE.MeshBasicNodeMaterial;
  beamMat: THREE.MeshBasicNodeMaterial;
}

export interface VfxManager {
  group: THREE.Group;
  impactLight: THREE.PointLight;
  update: (state: InterpolatedState, events: ReplayEvent[], tickHz: number) => number;
  dispose: () => void;
}

export function createVfxManager(): VfxManager {
  const group = new THREE.Group();

  // Short-range dynamic point light snapped to the most recent active burst/reaction
  const impactLight = new THREE.PointLight(0xff8a3d, 0, 12.0, 1.8);
  impactLight.position.set(0, 1.5, 0);
  group.add(impactLight);

  // 1. Pooled Projectiles
  const projPool: PooledProjectile[] = [];
  const projSphereGeo = new THREE.IcosahedronGeometry(1.0, 1);
  const projTailGeo = new THREE.ConeGeometry(0.65, 2.8, 8);
  projTailGeo.rotateZ(Math.PI / 2);
  projTailGeo.translate(-1.3, 0, 0);
  const projRingGeo = new THREE.TorusGeometry(1.15, 0.14, 6, 18);
  projRingGeo.rotateY(Math.PI / 2);

  for (let i = 0; i < MAX_PROJECTILES; i++) {
    const g = new THREE.Group();
    g.visible = false;
    const coreMat = new THREE.MeshStandardNodeMaterial({
      color: 0xff6b2b,
      emissive: new THREE.Color(0xff8a3d),
      emissiveIntensity: 2.2,
      roughness: 0.15,
      metalness: 0.1,
    });
    const tailMat = new THREE.MeshBasicNodeMaterial({
      color: 0xff6b2b,
      transparent: true,
      opacity: 0.6,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const core = new THREE.Mesh(projSphereGeo, coreMat);
    const tail = new THREE.Mesh(projTailGeo, tailMat);
    const ring = new THREE.Mesh(projRingGeo, tailMat);
    g.add(core, tail, ring);
    group.add(g);
    projPool.push({ group: g, core, tail, ring, coreMat, tailMat });
  }

  // 2. Pooled Zones
  const zonePool: PooledZone[] = [];
  const unitDiskGeo = new THREE.CircleGeometry(1.0, 32);
  unitDiskGeo.rotateX(-Math.PI / 2);
  const moltenMat = createMoltenMaterial();
  const steamMat = createCloudZoneMaterial(0xe2e8f0, 0.62);
  const mistMat = createCloudZoneMaterial(0x38bdf8, 0.42);
  const fireTrailMat = createCloudZoneMaterial(0xff6b2b, 0.72);
  const waterWakeMat = createCloudZoneMaterial(0x22d3ee, 0.55);
  const vortexRingGeo = new THREE.TorusGeometry(0.85, 0.06, 8, 28);
  vortexRingGeo.rotateX(Math.PI / 2);
  const vortexMat = new THREE.MeshBasicNodeMaterial({
    color: 0xc4b5fd,
    transparent: true,
    opacity: 0.75,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const dustGeo = new THREE.CylinderGeometry(0.95, 0.45, 1.0, 18, 1, true);
  dustGeo.translate(0, 0.5, 0);
  const dustShader = createFresnelEnergyMaterial(0xeab308, 0.65);
  const teleOuterGeo = new THREE.RingGeometry(0.88, 1.0, 40);
  teleOuterGeo.rotateX(-Math.PI / 2);
  const teleInnerGeo = new THREE.CircleGeometry(1.0, 36);
  teleInnerGeo.rotateX(-Math.PI / 2);
  const teleOuterMat = new THREE.MeshBasicNodeMaterial({
    color: 0xff5a1f,
    transparent: true,
    opacity: 0.92,
    side: THREE.DoubleSide,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const teleInnerMat = new THREE.MeshBasicNodeMaterial({
    color: 0xff6b2b,
    transparent: true,
    opacity: 0.24,
    side: THREE.DoubleSide,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  for (let i = 0; i < MAX_ZONES; i++) {
    const g = new THREE.Group();
    g.visible = false;

    const moltenDisk = new THREE.Mesh(unitDiskGeo, moltenMat);
    moltenDisk.position.y = 0.04;

    const steamLow = new THREE.Mesh(unitDiskGeo, steamMat);
    steamLow.position.y = 0.55;
    const steamHigh = new THREE.Mesh(unitDiskGeo, steamMat);
    steamHigh.position.y = 1.35;

    const mistLow = new THREE.Mesh(unitDiskGeo, mistMat);
    mistLow.position.y = 0.45;
    const mistHigh = new THREE.Mesh(unitDiskGeo, mistMat);
    mistHigh.position.y = 1.15;

    const vortexRings = [0, 1, 2].map(() => new THREE.Mesh(vortexRingGeo, vortexMat));
    const dustColumn = new THREE.Mesh(dustGeo, dustShader.mat);
    const telegraphOuter = new THREE.Mesh(teleOuterGeo, teleOuterMat);
    telegraphOuter.position.y = 0.05;
    const telegraphInner = new THREE.Mesh(teleInnerGeo, teleInnerMat);
    telegraphInner.position.y = 0.04;

    const fireTrail = new THREE.Mesh(unitDiskGeo, fireTrailMat);
    fireTrail.position.y = 0.04;
    const waterWake = new THREE.Mesh(unitDiskGeo, waterWakeMat);
    waterWake.position.y = 0.035;

    g.add(
      moltenDisk,
      steamLow,
      steamHigh,
      mistLow,
      mistHigh,
      ...vortexRings,
      dustColumn,
      telegraphOuter,
      telegraphInner,
      fireTrail,
      waterWake
    );
    group.add(g);
    zonePool.push({
      group: g,
      moltenDisk,
      steamLow,
      steamHigh,
      mistLow,
      mistHigh,
      vortexRings,
      dustColumn,
      telegraphOuter,
      telegraphInner,
      fireTrail,
      waterWake,
    });
  }

  // 3. Pooled Dynamic Earthen Pillars
  const pillarPool: PooledPillar[] = [];
  const pillarBodyGeo = new THREE.CylinderGeometry(0.84, 1.0, 1.0, 6);
  pillarBodyGeo.translate(0, 0.5, 0);
  const pillarCapGeo = new THREE.CylinderGeometry(0.62, 0.86, 0.16, 6);
  pillarCapGeo.translate(0, 1.05, 0);

  for (let i = 0; i < MAX_PILLARS; i++) {
    const g = new THREE.Group();
    g.visible = false;
    const { mat, uDamage, uAccent } = createDynPillarMaterial();
    const body = new THREE.Mesh(pillarBodyGeo, mat);
    body.castShadow = true;
    body.receiveShadow = true;
    const cap = new THREE.Mesh(pillarCapGeo, mat);
    cap.castShadow = true;
    g.add(body, cap);
    group.add(g);
    pillarPool.push({ group: g, body, cap, uDamage, uAccent });
  }

  // 4. Pooled Event Bursts (deterministic by replay timeSec!)
  const MAX_BURSTS = 10;
  const burstPool: PooledBurst[] = [];
  const burstRingGeo = new THREE.RingGeometry(0.75, 1.0, 32);
  burstRingGeo.rotateX(-Math.PI / 2);
  const burstCoreGeo = new THREE.IcosahedronGeometry(0.75, 1);
  const burstBeamGeo = new THREE.CylinderGeometry(0.55, 0.9, 5.5, 16, 1, true);
  burstBeamGeo.translate(0, 2.75, 0);

  for (let i = 0; i < MAX_BURSTS; i++) {
    const g = new THREE.Group();
    g.visible = false;
    const ringMat = new THREE.MeshBasicNodeMaterial({
      color: 0xff8a3d,
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const coreMat = new THREE.MeshBasicNodeMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.8,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const beamMat = new THREE.MeshBasicNodeMaterial({
      color: 0xfde047,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const ring = new THREE.Mesh(burstRingGeo, ringMat);
    ring.position.y = 0.08;
    const core = new THREE.Mesh(burstCoreGeo, coreMat);
    core.position.y = 0.7;
    const beam = new THREE.Mesh(burstBeamGeo, beamMat);
    g.add(ring, core, beam);
    group.add(g);
    burstPool.push({ group: g, ring, core, beam, ringMat, coreMat, beamMat });
  }

  const tmpPos = new THREE.Vector3();

  const updateProjectile = (slot: PooledProjectile, p: ProjectileTick, timeSec: number) => {
    slot.group.visible = true;
    simToWorld(p.x, p.y, Math.max(0.35, p.z), tmpPos);
    slot.group.position.copy(tmpPos);
    const angle = Math.atan2(p.vy, p.vx);
    slot.group.rotation.y = angle;

    const col = getElementColor(p.elementId);
    const em = getElementEmissive(p.elementId);
    slot.coreMat.color.copy(col);
    slot.coreMat.emissive.copy(em);
    slot.coreMat.emissiveIntensity = getElementBloomBoost(p.elementId) * 1.15;
    slot.tailMat.color.copy(em);

    const r = Math.max(0.22, p.radius);
    if (p.abilityId === 7) {
      // Frost Lance: sleek elongated needle
      slot.core.scale.set(r * 2.4, r * 0.55, r * 0.55);
      slot.tail.visible = true;
      slot.tail.scale.set(r * 1.1, r * 0.5, r * 0.5);
      slot.ring.visible = false;
    } else if (p.abilityId === 10) {
      // Stone Shard: chunky tumbling boulder
      slot.core.scale.set(r * 1.15, r * 1.0, r * 1.15);
      slot.core.rotation.set(timeSec * 6, timeSec * 5, 0);
      slot.tail.visible = false;
      slot.ring.visible = false;
    } else if (p.abilityId === 13) {
      // Gale Crescent: wide sweeping wind blade
      slot.core.scale.set(r * 0.7, r * 0.35, r * 2.2);
      slot.tail.visible = false;
      slot.ring.visible = true;
      slot.ring.scale.setScalar(r * 1.1);
    } else {
      // Fireball & elemental bolts
      slot.core.scale.setScalar(r);
      slot.core.rotation.set(0, timeSec * 7, 0);
      slot.tail.visible = true;
      slot.tail.scale.setScalar(r);
      slot.ring.visible = p.radius > 0.55;
      slot.ring.scale.setScalar(r * 1.25);
    }
  };

  const updateZone = (slot: PooledZone, z: ZoneTick, timeSec: number) => {
    slot.group.visible = true;
    simToWorld(z.x, z.y, z.z, tmpPos);
    slot.group.position.copy(tmpPos);

    slot.moltenDisk.visible = false;
    slot.steamLow.visible = false;
    slot.steamHigh.visible = false;
    slot.mistLow.visible = false;
    slot.mistHigh.visible = false;
    slot.vortexRings.forEach((r) => (r.visible = false));
    slot.dustColumn.visible = false;
    slot.telegraphOuter.visible = false;
    slot.telegraphInner.visible = false;
    slot.fireTrail.visible = false;
    slot.waterWake.visible = false;

    const r = Math.max(0.4, z.radius);
    const h = Math.max(0.4, z.height);

    switch (z.kind) {
      case ZONE_KINDS.MOLTEN:
        slot.moltenDisk.visible = true;
        slot.moltenDisk.scale.set(r, 1, r);
        break;
      case ZONE_KINDS.STEAM:
        slot.steamLow.visible = true;
        slot.steamHigh.visible = true;
        slot.steamLow.scale.set(r * 1.02, 1, r * 1.02);
        slot.steamHigh.scale.set(r * 0.84, 1, r * 0.84);
        slot.steamLow.position.y = 0.55 + Math.sin(timeSec * 2.2) * 0.1;
        slot.steamHigh.position.y = 1.45 + Math.cos(timeSec * 1.9) * 0.12;
        break;
      case ZONE_KINDS.MIST:
        slot.mistLow.visible = true;
        slot.mistHigh.visible = true;
        slot.mistLow.scale.set(r, 1, r);
        slot.mistHigh.scale.set(r * 0.8, 1, r * 0.8);
        break;
      case ZONE_KINDS.VORTEX:
        slot.vortexRings.forEach((ring, idx) => {
          ring.visible = true;
          const phase = (timeSec * 1.8 + idx / 3) % 1;
          ring.position.y = 0.25 + phase * h;
          const rs = r * (0.45 + phase * 0.6);
          ring.scale.set(rs, rs, 1);
          ring.rotation.z = timeSec * 5.0 * (idx % 2 === 0 ? 1 : -1);
        });
        break;
      case ZONE_KINDS.DUST_DEVIL:
        slot.dustColumn.visible = true;
        slot.dustColumn.scale.set(r * 0.72, h, r * 0.72);
        slot.dustColumn.rotation.y = timeSec * 6.5;
        break;
      case ZONE_KINDS.INFERNO_TELEGRAPH: {
        slot.telegraphOuter.visible = true;
        slot.telegraphInner.visible = true;
        slot.telegraphOuter.scale.set(r, 1, r);
        const pulse = 0.35 + ((timeSec * 2.2) % 0.65);
        slot.telegraphInner.scale.set(r * pulse, 1, r * pulse);
        break;
      }
      case ZONE_KINDS.FIRE_TRAIL:
        slot.fireTrail.visible = true;
        slot.fireTrail.scale.set(r, 1, r);
        break;
      case ZONE_KINDS.WATER_WAKE:
      default:
        slot.waterWake.visible = true;
        slot.waterWake.scale.set(r, 1, r);
        break;
    }
  };

  const updatePillar = (slot: PooledPillar, p: DynPillarTick) => {
    slot.group.visible = true;
    simToWorld(p.x, p.y, p.z, tmpPos);
    slot.group.position.copy(tmpPos);
    slot.group.scale.set(p.radius, Math.max(0.08, p.height), p.radius);
    slot.uDamage.value = Math.max(0, Math.min(1, 1.0 - p.hpPct));
    slot.uAccent.value.setHex(p.hpPct < 0.5 ? 0xff6b2b : 0x4ade80);
  };

  const update = (state: InterpolatedState, events: ReplayEvent[], tickHz: number): number => {
    const t = state.timeSec;

    // Projectiles
    for (let i = 0; i < MAX_PROJECTILES; i++) {
      if (i < state.projectiles.length) {
        updateProjectile(projPool[i], state.projectiles[i], t);
      } else {
        projPool[i].group.visible = false;
      }
    }

    // Zones
    for (let i = 0; i < MAX_ZONES; i++) {
      if (i < state.zones.length) {
        updateZone(zonePool[i], state.zones[i], t);
      } else {
        zonePool[i].group.visible = false;
      }
    }

    // Dynamic Pillars
    for (let i = 0; i < MAX_PILLARS; i++) {
      if (i < state.dynPillars.length) {
        updatePillar(pillarPool[i], state.dynPillars[i]);
      } else {
        pillarPool[i].group.visible = false;
      }
    }

    // Deterministic event bursts within [0..0.75s] after event timestamp
    let burstIdx = 0;
    let shakeIntensity = 0;
    let bestLightIntensity = 0;

    for (let i = 0; i < events.length && burstIdx < MAX_BURSTS; i++) {
      const ev = events[i];
      const evTime = ev.tick / tickHz;
      const age = t - evTime;
      const dur = ev.type === 'ko' || ev.type === 'shrine_capture' ? 0.9 : 0.65;
      if (age < 0 || age > dur) continue;
      if (ev.type === 'cast_start') continue;

      const u = age / dur;
      const fade = (1 - u) * (1 - u);
      const b = burstPool[burstIdx++];
      b.group.visible = true;
      simToWorld(ev.x, ev.y, ev.z, tmpPos);
      b.group.position.copy(tmpPos);

      let hex = 0x38bdf8;
      let maxRadius = 2.4;
      let showBeam = false;

      if (ev.type === 'reaction') {
        const meta = REACTION_META[ev.reaction_id];
        hex = meta ? new THREE.Color(meta.color).getHex() : 0xff8a3d;
        maxRadius = 3.6;
        showBeam = ev.reaction_id === 2 || ev.reaction_id === 3 || ev.reaction_id === 4;
        shakeIntensity = Math.max(shakeIntensity, fade * 0.28);
      } else if (ev.type === 'feint_cancel') {
        hex = 0xe879f9;
        maxRadius = 2.1;
      } else if (ev.type === 'guard_block') {
        hex = 0x38e8ff;
        maxRadius = 1.9;
      } else if (ev.type === 'shrine_capture') {
        hex = 0xfde047;
        maxRadius = 4.2;
        showBeam = true;
        shakeIntensity = Math.max(shakeIntensity, fade * 0.22);
      } else if (ev.type === 'ko') {
        hex = 0xff5a1f;
        maxRadius = 5.2;
        showBeam = true;
        shakeIntensity = Math.max(shakeIntensity, fade * 0.42);
      } else if (ev.type === 'pillar_break') {
        hex = 0xd4af37;
        maxRadius = 2.8;
        shakeIntensity = Math.max(shakeIntensity, fade * 0.18);
      } else {
        hex = 0xff8a3d;
        maxRadius = 1.7;
      }

      b.ringMat.color.setHex(hex);
      b.ringMat.opacity = fade * 0.9;
      const ringScale = 0.4 + Math.sqrt(u) * maxRadius;
      b.ring.scale.set(ringScale, 1, ringScale);

      b.coreMat.color.setHex(hex);
      b.coreMat.opacity = fade * 0.72;
      b.core.scale.setScalar(Math.max(0.05, (1 - u * 0.7) * (maxRadius * 0.35)));

      b.beam.visible = showBeam;
      if (showBeam) {
        b.beamMat.color.setHex(hex);
        b.beamMat.opacity = fade * 0.55;
        b.beam.scale.set(0.6 + u * 0.8, 1, 0.6 + u * 0.8);
      }

      const lightPow = fade * (showBeam ? 7.5 : 4.0);
      if (lightPow > bestLightIntensity) {
        bestLightIntensity = lightPow;
        impactLight.color.setHex(hex);
        impactLight.position.set(tmpPos.x, tmpPos.y + 1.4, tmpPos.z);
      }
    }

    for (let i = burstIdx; i < MAX_BURSTS; i++) {
      burstPool[i].group.visible = false;
    }

    impactLight.intensity = bestLightIntensity;
    return shakeIntensity;
  };

  const dispose = () => {
    group.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  };

  return { group, impactLight, update, dispose };
}
