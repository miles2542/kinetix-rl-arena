import * as THREE from 'three/webgpu';
import type { ArenaHeader, ObjectiveTick } from '../replay/types';
import {
  createArenaFloorMaterial,
  createBasaltMaterial,
  createStormMaterial,
} from './materials';
import { PALETTE, simToWorld } from './theme';

export interface ArenaVisuals {
  group: THREE.Group;
  shrineCrystal: THREE.Mesh;
  shrineOrbitRing: THREE.Mesh;
  shrineProgressRing: THREE.Mesh;
  shrineLight: THREE.PointLight;
  stormCylinder: THREE.Mesh;
  ambientMotes: THREE.Points;
  update: (timeSec: number, objective: ObjectiveTick) => void;
  dispose: () => void;
}

function createOctagonShape(radius: number): THREE.Shape {
  const shape = new THREE.Shape();
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4 + Math.PI / 8;
    const x = Math.cos(a) * radius;
    const y = Math.sin(a) * radius;
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();
  return shape;
}

export function buildArenaVisuals(arena: ArenaHeader): ArenaVisuals {
  const group = new THREE.Group();
  const radius = arena.radius || 16.0;
  // Circumradius of octagon inscribed at apothem = radius
  const octCircumRadius = radius / Math.cos(Math.PI / 8);

  const floorMat = createArenaFloorMaterial(radius);
  const basaltMat = createBasaltMaterial(0x212b42);
  const darkRimMat = createBasaltMaterial(0x141c2e);
  const metallicTrimMat = new THREE.MeshStandardNodeMaterial({
    color: 0x3b4863,
    roughness: 0.28,
    metalness: 0.82,
  });

  // 1. Main octagonal obsidian slab with crisp bevel
  const slabGeo = new THREE.CylinderGeometry(octCircumRadius, octCircumRadius * 0.96, 1.1, 8, 1);
  slabGeo.rotateY(Math.PI / 8);
  const slabMesh = new THREE.Mesh(slabGeo, darkRimMat);
  slabMesh.position.y = -0.56;
  slabMesh.receiveShadow = true;
  group.add(slabMesh);

  // Top playing surface with SDF etched tactical rings (zero z-fighting!)
  const topGeo = new THREE.CircleGeometry(octCircumRadius * 0.992, 8);
  topGeo.rotateX(-Math.PI / 2);
  topGeo.rotateY(Math.PI / 8);
  const topMesh = new THREE.Mesh(topGeo, floorMat);
  topMesh.position.y = 0.0;
  topMesh.receiveShadow = true;
  group.add(topMesh);

  // Beveled outer stone parapet rim (subtle 0.16m lip framing the octagon)
  const outerShape = createOctagonShape(octCircumRadius * 1.035);
  const holePath = createOctagonShape(octCircumRadius * 0.985);
  outerShape.holes.push(holePath);
  const rimGeo = new THREE.ExtrudeGeometry(outerShape, {
    depth: 0.22,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.08,
    bevelSegments: 2,
  });
  rimGeo.rotateX(Math.PI / 2);
  const rimMesh = new THREE.Mesh(rimGeo, basaltMat);
  rimMesh.position.y = 0.16;
  rimMesh.castShadow = true;
  rimMesh.receiveShadow = true;
  group.add(rimMesh);

  // Floating beneath-chasm architectural under-buttresses & drifting basalt shards
  const underCoreGeo = new THREE.ConeGeometry(octCircumRadius * 0.62, 7.5, 8);
  underCoreGeo.rotateX(Math.PI);
  underCoreGeo.rotateY(Math.PI / 8);
  const underCore = new THREE.Mesh(underCoreGeo, darkRimMat);
  underCore.position.y = -4.8;
  group.add(underCore);

  const shardGeo = new THREE.OctahedronGeometry(1.0, 0);
  const shardPositions = [
    [-21, -3.5, -14, 1.3],
    [22, -4.2, -11, 1.6],
    [-19, -5.0, 16, 1.4],
    [20, -2.8, 15, 1.1],
    [0, -4.5, -24, 1.8],
    [-24, -2.4, 2, 1.2],
  ];
  for (const [sx, sy, sz, sc] of shardPositions) {
    const shard = new THREE.Mesh(shardGeo, darkRimMat);
    shard.position.set(sx, sy, sz);
    shard.scale.set(sc * 0.8, sc * 1.6, sc * 0.8);
    shard.rotation.set(sx * 0.1, sz * 0.1, 0.25);
    group.add(shard);
  }

  // 2. Four Tall Carved Basalt LoS Monoliths with bioluminescent accent bands
  const monoBandMat = new THREE.MeshStandardNodeMaterial({
    color: 0x38bdf8,
    emissive: new THREE.Color(0x22d3ee),
    emissiveIntensity: 1.5,
    roughness: 0.2,
    metalness: 0.5,
  });

  for (const m of arena.monoliths) {
    const mGroup = new THREE.Group();
    simToWorld(m.x, m.y, 0, mGroup.position);

    // Base plinth step
    const baseGeo = new THREE.CylinderGeometry(m.r * 1.06, m.r * 1.14, 0.35, 6);
    const base = new THREE.Mesh(baseGeo, darkRimMat);
    base.position.y = 0.175;
    base.castShadow = true;
    base.receiveShadow = true;
    mGroup.add(base);

    // Main tapered hexagonal obelisk body
    const bodyGeo = new THREE.CylinderGeometry(m.r * 0.78, m.r * 0.96, m.h - 0.55, 6);
    const body = new THREE.Mesh(bodyGeo, basaltMat);
    body.position.y = 0.35 + (m.h - 0.55) / 2;
    body.castShadow = true;
    body.receiveShadow = true;
    mGroup.add(body);

    // Chamfered metallic crown cap
    const capGeo = new THREE.CylinderGeometry(m.r * 0.52, m.r * 0.82, 0.28, 6);
    const cap = new THREE.Mesh(capGeo, metallicTrimMat);
    cap.position.y = m.h - 0.08;
    cap.castShadow = true;
    mGroup.add(cap);

    // Recessed bioluminescent energy band near top
    const bandGeo = new THREE.CylinderGeometry(m.r * 0.85, m.r * 0.85, 0.11, 6);
    const band = new THREE.Mesh(bandGeo, monoBandMat);
    band.position.y = m.h * 0.72;
    mGroup.add(band);

    group.add(mGroup);
  }

  // 3. Two Elevated +1.2m Flank Plinths with sloped circular ramps
  const plinthEdgeMat = new THREE.MeshStandardNodeMaterial({
    color: 0xd4af37,
    emissive: new THREE.Color(0xd4af37),
    emissiveIntensity: 0.85,
    roughness: 0.3,
    metalness: 0.7,
  });

  for (const pl of arena.plinths) {
    const pGroup = new THREE.Group();
    simToWorld(pl.x, pl.y, 0, pGroup.position);

    // Sloped ramp frustum (outer ramp_r to top_r, height h)
    const rampGeo = new THREE.CylinderGeometry(pl.top_r, pl.ramp_r, pl.h, 16);
    const ramp = new THREE.Mesh(rampGeo, basaltMat);
    ramp.position.y = pl.h / 2;
    ramp.castShadow = true;
    ramp.receiveShadow = true;
    pGroup.add(ramp);

    // Crisp metallic top rim ring
    const topRimGeo = new THREE.TorusGeometry(pl.top_r * 0.96, 0.05, 8, 32);
    topRimGeo.rotateX(Math.PI / 2);
    const topRim = new THREE.Mesh(topRimGeo, plinthEdgeMat);
    topRim.position.y = pl.h + 0.02;
    pGroup.add(topRim);

    group.add(pGroup);
  }

  // 4. Central Spirit Shrine (Floating Crystal + Orbiting Ring + Capture Progress Ring)
  const shrinePos = simToWorld(arena.shrine.x, arena.shrine.y, 0);
  const shrineGroup = new THREE.Group();
  shrineGroup.position.copy(shrinePos);

  const daisGeo = new THREE.CylinderGeometry(0.95, 1.25, 0.22, 8);
  const dais = new THREE.Mesh(daisGeo, metallicTrimMat);
  dais.position.y = 0.11;
  dais.receiveShadow = true;
  shrineGroup.add(dais);

  const crystalMat = new THREE.MeshStandardNodeMaterial({
    color: PALETTE.shrineNeutral,
    emissive: new THREE.Color(PALETTE.shrineNeutral),
    emissiveIntensity: 2.0,
    roughness: 0.12,
    metalness: 0.2,
  });
  const crystalGeo = new THREE.OctahedronGeometry(0.56, 0);
  crystalGeo.scale(0.75, 1.55, 0.75);
  const shrineCrystal = new THREE.Mesh(crystalGeo, crystalMat);
  shrineCrystal.position.y = 1.65;
  shrineCrystal.castShadow = true;
  shrineGroup.add(shrineCrystal);

  const orbitMat = new THREE.MeshBasicNodeMaterial({
    color: 0x38e8ff,
    transparent: true,
    opacity: 0.85,
  });
  const shrineOrbitRing = new THREE.Mesh(new THREE.TorusGeometry(0.92, 0.035, 8, 36), orbitMat);
  shrineOrbitRing.position.y = 1.65;
  shrineGroup.add(shrineOrbitRing);

  // Ground capture progress ring
  const progressGeo = new THREE.RingGeometry(arena.shrine.r - 0.18, arena.shrine.r + 0.04, 48);
  progressGeo.rotateX(-Math.PI / 2);
  const progressMat = new THREE.MeshBasicNodeMaterial({
    color: 0x38e8ff,
    transparent: true,
    opacity: 0.75,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const shrineProgressRing = new THREE.Mesh(progressGeo, progressMat);
  shrineProgressRing.position.y = 0.035;
  shrineGroup.add(shrineProgressRing);

  const shrineLight = new THREE.PointLight(PALETTE.shrineNeutral, 3.2, 11.0, 1.6);
  shrineLight.position.set(0, 1.8, 0);
  shrineGroup.add(shrineLight);

  group.add(shrineGroup);

  // 5. Overtime Storm Shrinking Perimeter Cylinder
  const stormGeo = new THREE.CylinderGeometry(1.0, 1.0, 4.0, 64, 1, true);
  stormGeo.translate(0, 2.0, 0);
  const stormMat = createStormMaterial();
  const stormCylinder = new THREE.Mesh(stormGeo, stormMat);
  stormCylinder.visible = false;
  group.add(stormCylinder);

  // 6. Subtle Ambient Chasm Bioluminescent Dust Motes
  const moteCount = 120;
  const motePositions = new Float32Array(moteCount * 3);
  for (let i = 0; i < moteCount; i++) {
    const a = (i * 2.39996) % (Math.PI * 2);
    const dist = 12 + ((i * 7.13) % 14);
    motePositions[i * 3] = Math.cos(a) * dist;
    motePositions[i * 3 + 1] = -3.0 + ((i * 1.73) % 8.5);
    motePositions[i * 3 + 2] = Math.sin(a) * dist;
  }
  const moteGeo = new THREE.BufferGeometry();
  moteGeo.setAttribute('position', new THREE.BufferAttribute(motePositions, 3));
  const moteMat = new THREE.PointsMaterial({
    color: 0x67e8f9,
    size: 0.14,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const ambientMotes = new THREE.Points(moteGeo, moteMat);
  group.add(ambientMotes);

  const update = (timeSec: number, objective: ObjectiveTick) => {
    // Shrine crystal animation & state color
    const active = objective.shrineActive;
    const teamColor =
      objective.shrineTeam === 0
        ? PALETTE.team0
        : objective.shrineTeam === 1
          ? PALETTE.team1
          : PALETTE.shrineNeutral;

    shrineCrystal.position.y = (active ? 1.75 : 1.15) + Math.sin(timeSec * 2.4) * 0.16;
    shrineCrystal.rotation.y = timeSec * (active ? 1.4 : 0.45);
    shrineCrystal.scale.setScalar(active ? 1.0 + objective.shrineProgress * 0.22 : 0.55);

    crystalMat.color.setHex(teamColor);
    crystalMat.emissive.setHex(teamColor);
    crystalMat.emissiveIntensity = active ? 2.1 + Math.sin(timeSec * 5.0) * 0.35 : 0.45;

    shrineOrbitRing.visible = active;
    shrineOrbitRing.position.y = shrineCrystal.position.y;
    shrineOrbitRing.rotation.x = Math.PI * 0.38 + Math.sin(timeSec * 1.5) * 0.25;
    shrineOrbitRing.rotation.y = -timeSec * 1.8;
    orbitMat.color.setHex(teamColor);

    shrineProgressRing.visible = active;
    progressMat.color.setHex(teamColor);
    progressMat.opacity = active ? 0.35 + objective.shrineProgress * 0.6 : 0;
    const ringScale = 0.72 + objective.shrineProgress * 0.28;
    shrineProgressRing.scale.set(ringScale, 1, ringScale);

    shrineLight.color.setHex(teamColor);
    shrineLight.intensity = active ? 3.5 + objective.shrineProgress * 2.5 : 0.8;

    // Overtime Storm perimeter
    stormCylinder.visible = objective.stormActive;
    if (objective.stormActive) {
      const r = Math.max(1.5, objective.stormRadius);
      stormCylinder.scale.set(r, 1, r);
    }

    // Gentle mote drift
    ambientMotes.rotation.y = timeSec * 0.035;
  };

  const dispose = () => {
    group.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Points) {
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  };

  return {
    group,
    shrineCrystal,
    shrineOrbitRing,
    shrineProgressRing,
    shrineLight,
    stormCylinder,
    ambientMotes,
    update,
    dispose,
  };
}
