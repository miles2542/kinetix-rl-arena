import * as THREE from 'three/webgpu';
import {
  ELEMENT_AVATAR,
  STATE_FLAGS,
  STATUS_BITS,
  abilityToElementIndex,
  elementMaskToList,
} from '../replay/constants';
import type { FighterHeader, FighterTick } from '../replay/types';
import { createFresnelEnergyMaterial } from './materials';
import {
  PALETTE,
  getElementBloomBoost,
  getElementColor,
  getElementEmissive,
  getLoadoutPrimaryColor,
  simAimToWorldYaw,
  simToWorld,
} from './theme';

export interface FighterRig {
  slot: number;
  root: THREE.Group;
  update: (tick: FighterTick, timeSec: number) => void;
  dispose: () => void;
}

export function createFighterRig(header: FighterHeader): FighterRig {
  const root = new THREE.Group();
  const mask = header.element_mask || 1;
  const elements = elementMaskToList(mask);
  const isAvatar = (mask & ELEMENT_AVATAR) === ELEMENT_AVATAR;
  const primaryColor = getLoadoutPrimaryColor(mask);
  const teamColorHex = header.team === 0 ? PALETTE.team0 : PALETTE.team1;

  // Ground anchor (stays at y = ground level for shadow decal & sigil ring)
  const groundGroup = new THREE.Group();
  root.add(groundGroup);

  // Subtle base elemental sigil ring
  const sigilGeo = new THREE.RingGeometry(0.62, 0.78, 32);
  sigilGeo.rotateX(-Math.PI / 2);
  const sigilMat = new THREE.MeshBasicNodeMaterial({
    color: teamColorHex,
    transparent: true,
    opacity: 0.72,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const sigilMesh = new THREE.Mesh(sigilGeo, sigilMat);
  sigilMesh.position.y = 0.03;
  groundGroup.add(sigilMesh);

  // Inner direction chevron on ground ring
  const chevronGeo = new THREE.ConeGeometry(0.18, 0.36, 3);
  chevronGeo.rotateZ(-Math.PI / 2);
  const chevronMat = new THREE.MeshBasicNodeMaterial({
    color: primaryColor,
    transparent: true,
    opacity: 0.9,
  });
  const chevron = new THREE.Mesh(chevronGeo, chevronMat);
  chevron.position.set(0.88, 0.05, 0);
  groundGroup.add(chevron);

  // Airborne shadow disc (visible & shrinks slightly as fighter vaults upward)
  const shadowGeo = new THREE.CircleGeometry(0.58, 24);
  shadowGeo.rotateX(-Math.PI / 2);
  const shadowMat = new THREE.MeshBasicNodeMaterial({
    color: 0x05070c,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
  });
  const shadowDisc = new THREE.Mesh(shadowGeo, shadowMat);
  shadowDisc.position.y = 0.02;
  groundGroup.add(shadowDisc);

  // Vertical airborne height tether line
  const tetherGeo = new THREE.CylinderGeometry(0.025, 0.025, 1.0, 6);
  tetherGeo.translate(0, 0.5, 0);
  const tetherMat = new THREE.MeshBasicNodeMaterial({
    color: primaryColor,
    transparent: true,
    opacity: 0.4,
    depthWrite: false,
  });
  const tether = new THREE.Mesh(tetherGeo, tetherMat);
  tether.visible = false;
  groundGroup.add(tether);

  // Body pivot (elevates with z, banks with velocity, rotates with aim)
  const bodyPivot = new THREE.Group();
  root.add(bodyPivot);

  const armorMat = new THREE.MeshStandardNodeMaterial({
    color: 0x1e2638,
    roughness: 0.34,
    metalness: 0.68,
  });
  const darkMantleMat = new THREE.MeshStandardNodeMaterial({
    color: 0x111726,
    roughness: 0.52,
    metalness: 0.25,
  });
  const coreMat = new THREE.MeshStandardNodeMaterial({
    color: primaryColor,
    emissive: primaryColor,
    emissiveIntensity: 1.9,
    roughness: 0.15,
    metalness: 0.1,
  });

  // 1. Floating beveled construct torso (tapered hexagonal prism + lower robe skirt)
  const lowerBodyGeo = new THREE.CylinderGeometry(0.32, 0.46, 0.52, 6);
  const lowerBody = new THREE.Mesh(lowerBodyGeo, darkMantleMat);
  lowerBody.position.y = 0.44;
  lowerBody.castShadow = true;
  lowerBody.receiveShadow = true;
  bodyPivot.add(lowerBody);

  const torsoGeo = new THREE.CylinderGeometry(0.42, 0.28, 0.58, 6);
  const torso = new THREE.Mesh(torsoGeo, armorMat);
  torso.position.y = 0.96;
  torso.castShadow = true;
  torso.receiveShadow = true;
  bodyPivot.add(torso);

  // Glowing chest reactor core
  const reactorGeo = new THREE.OctahedronGeometry(0.2, 0);
  const reactor = new THREE.Mesh(reactorGeo, coreMat);
  reactor.position.set(0.24, 0.98, 0);
  bodyPivot.add(reactor);

  // Sculpted shoulder pauldrons
  const pauldronGeo = new THREE.BoxGeometry(0.32, 0.16, 0.34);
  const leftPauldron = new THREE.Mesh(pauldronGeo, armorMat);
  leftPauldron.position.set(0.0, 1.18, -0.44);
  leftPauldron.rotation.x = 0.28;
  leftPauldron.castShadow = true;
  bodyPivot.add(leftPauldron);

  const rightPauldron = new THREE.Mesh(pauldronGeo, armorMat);
  rightPauldron.position.set(0.0, 1.18, 0.44);
  rightPauldron.rotation.x = -0.28;
  rightPauldron.castShadow = true;
  bodyPivot.add(rightPauldron);

  // 2. Hooded / Crested Construct-Monk Helm (facing local +X)
  const headGroup = new THREE.Group();
  headGroup.position.y = 1.46;
  bodyPivot.add(headGroup);

  const helmGeo = new THREE.OctahedronGeometry(0.27, 1);
  helmGeo.scale(1.12, 0.95, 0.92);
  const helm = new THREE.Mesh(helmGeo, armorMat);
  helm.castShadow = true;
  headGroup.add(helm);

  // Swept monk crest / hood crown
  const crestGeo = new THREE.ConeGeometry(0.16, 0.42, 4);
  crestGeo.rotateZ(Math.PI * 0.36);
  const crest = new THREE.Mesh(crestGeo, darkMantleMat);
  crest.position.set(-0.14, 0.16, 0);
  headGroup.add(crest);

  // Glowing visor slit facing +X
  const visorGeo = new THREE.BoxGeometry(0.16, 0.065, 0.3);
  const visor = new THREE.Mesh(visorGeo, coreMat);
  visor.position.set(0.22, 0.02, 0);
  headGroup.add(visor);

  // 3. Hovering Kinetic Gauntlets / Bracers (animated on cast / guard / idle)
  const handGeo = new THREE.OctahedronGeometry(0.14, 0);
  handGeo.scale(1.35, 0.85, 0.85);
  const leftHand = new THREE.Mesh(handGeo, armorMat);
  const rightHand = new THREE.Mesh(handGeo, armorMat);
  leftHand.castShadow = true;
  rightHand.castShadow = true;
  bodyPivot.add(leftHand, rightHand);

  // Cast windup charge orb between gauntlets
  const chargeGeo = new THREE.IcosahedronGeometry(0.26, 1);
  const chargeMat = new THREE.MeshBasicNodeMaterial({
    color: primaryColor,
    transparent: true,
    opacity: 0.9,
  });
  const chargeOrb = new THREE.Mesh(chargeGeo, chargeMat);
  chargeOrb.position.set(0.72, 1.05, 0);
  chargeOrb.visible = false;
  bodyPivot.add(chargeOrb);

  // 4. Orbiting Elemental Crystal Shards (1..4 matching element_mask)
  const orbitGroup = new THREE.Group();
  orbitGroup.position.y = 1.24;
  bodyPivot.add(orbitGroup);

  const crystalMeshes: { mesh: THREE.Mesh; elemIdx: number; baseAngle: number }[] = [];
  const shardGeo = new THREE.OctahedronGeometry(0.19, 0);
  shardGeo.scale(0.72, 1.65, 0.72);
  const count = Math.max(1, elements.length);
  for (let i = 0; i < count; i++) {
    const el = elements[i] ?? { index: 0 };
    const col = getElementColor(el.index);
    const em = getElementEmissive(el.index);
    const mat = new THREE.MeshStandardNodeMaterial({
      color: col,
      emissive: em,
      emissiveIntensity: getElementBloomBoost(el.index),
      roughness: 0.1,
      metalness: 0.2,
    });
    const mesh = new THREE.Mesh(shardGeo, mat);
    const baseAngle = (i / count) * Math.PI * 2;
    orbitGroup.add(mesh);
    crystalMeshes.push({ mesh, elemIdx: el.index, baseAngle });
  }

  // Avatar 4-element rotating geometric prismatic halo behind shoulders
  let avatarHalo: THREE.Mesh | null = null;
  if (isAvatar) {
    const haloGeo = new THREE.TorusGeometry(0.76, 0.032, 8, 6);
    const haloMat = new THREE.MeshStandardNodeMaterial({
      color: 0xe0f2fe,
      emissive: new THREE.Color(0x67e8f9),
      emissiveIntensity: 2.2,
      roughness: 0.1,
      metalness: 0.4,
    });
    avatarHalo = new THREE.Mesh(haloGeo, haloMat);
    avatarHalo.position.set(-0.22, 1.38, 0);
    avatarHalo.rotation.y = Math.PI / 2;
    bodyPivot.add(avatarHalo);
  }

  // 5. Directional Frontal 120° Guard Shield (Fresnel TSL shader)
  const shieldGeo = new THREE.CylinderGeometry(
    0.96,
    0.96,
    1.35,
    24,
    1,
    true,
    -Math.PI / 3,
    (Math.PI * 2) / 3
  );
  // Rotate so the 120° arc faces local +X
  shieldGeo.rotateY(Math.PI / 2);
  const shieldShader = createFresnelEnergyMaterial(primaryColor.getHex(), 0.78);
  const guardShield = new THREE.Mesh(shieldGeo, shieldShader.mat);
  guardShield.position.y = 0.92;
  guardShield.visible = false;
  bodyPivot.add(guardShield);

  // 6. Status & Empowered Rings
  const empoweredGeo = new THREE.TorusGeometry(0.54, 0.03, 8, 32);
  empoweredGeo.rotateX(Math.PI / 2);
  const empoweredMat = new THREE.MeshBasicNodeMaterial({
    color: 0xfde047,
    transparent: true,
    opacity: 0.9,
  });
  const empoweredRing = new THREE.Mesh(empoweredGeo, empoweredMat);
  empoweredRing.position.y = 1.92;
  empoweredRing.visible = false;
  bodyPivot.add(empoweredRing);

  const stunGeo = new THREE.TorusGeometry(0.45, 0.04, 6, 8);
  stunGeo.rotateX(Math.PI / 2);
  const stunMat = new THREE.MeshBasicNodeMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.95,
  });
  const stunRing = new THREE.Mesh(stunGeo, stunMat);
  stunRing.position.y = 1.96;
  stunRing.visible = false;
  bodyPivot.add(stunRing);

  const statusAuraGeo = new THREE.SphereGeometry(0.76, 16, 12);
  const statusAuraShader = createFresnelEnergyMaterial(0xff6b2b, 0.45);
  const statusAura = new THREE.Mesh(statusAuraGeo, statusAuraShader.mat);
  statusAura.position.y = 0.95;
  statusAura.visible = false;
  bodyPivot.add(statusAura);

  const tmpPos = new THREE.Vector3();

  const update = (tick: FighterTick, timeSec: number) => {
    const active = (tick.stateFlags & STATE_FLAGS.ACTIVE) !== 0;
    const alive = (tick.stateFlags & STATE_FLAGS.ALIVE) !== 0;
    root.visible = active;
    if (!active) return;

    // Position root at (x, 0, -y) so groundGroup stays planted on floor/plinth
    simToWorld(tick.x, tick.y, 0, tmpPos);
    root.position.copy(tmpPos);

    const yaw = simAimToWorldYaw(tick.aim);
    groundGroup.rotation.y = yaw;

    // Elevation & subtle floating bob
    const hoverBob = alive ? Math.sin(timeSec * 3.8 + header.slot * 1.7) * 0.055 : 0;
    bodyPivot.position.y = tick.z + hoverBob;
    bodyPivot.rotation.y = yaw;

    // Velocity banking/lean in fighter-local frame
    const speed = Math.hypot(tick.vx, tick.vy);
    const cosA = Math.cos(tick.aim);
    const sinA = Math.sin(tick.aim);
    const fwdVel = tick.vx * cosA + tick.vy * sinA;
    const sideVel = -tick.vx * sinA + tick.vy * cosA;
    const isDashing = (tick.stateFlags & STATE_FLAGS.DASHING) !== 0;
    const leanFactor = isDashing ? 0.045 : 0.025;
    bodyPivot.rotation.z = alive ? Math.max(-0.34, Math.min(0.34, -fwdVel * leanFactor)) : Math.PI * 0.46;
    bodyPivot.rotation.x = alive ? Math.max(-0.28, Math.min(0.28, -sideVel * leanFactor)) : 0;

    // Airborne shadow & height tether
    const airborneHeight = Math.max(0, tick.z);
    const shadowScale = Math.max(0.45, 1.0 - airborneHeight * 0.18);
    shadowDisc.scale.setScalar(shadowScale);
    shadowMat.opacity = Math.max(0.15, 0.48 - airborneHeight * 0.12);
    tether.visible = airborneHeight > 0.35 && alive;
    if (tether.visible) {
      tether.scale.set(1, airborneHeight, 1);
    }

    // Hovering kinetic gauntlets animation
    const guarding = (tick.stateFlags & STATE_FLAGS.GUARDING) !== 0 && alive;
    const casting = tick.castAbility > 0 && tick.castProgress > 0.01 && alive;
    if (guarding) {
      leftHand.position.set(0.62, 1.05, -0.34);
      rightHand.position.set(0.62, 1.05, 0.34);
    } else if (casting) {
      const pull = 0.25 + tick.castProgress * 0.55;
      leftHand.position.set(pull, 1.06 + Math.sin(timeSec * 24) * 0.04, -0.38);
      rightHand.position.set(pull, 1.06 - Math.sin(timeSec * 24) * 0.04, 0.38);
    } else {
      const stride = Math.sin(timeSec * (4.0 + speed * 0.5)) * 0.12;
      leftHand.position.set(0.42 + stride, 0.92, -0.52);
      rightHand.position.set(0.42 - stride, 0.92, 0.52);
    }

    // Cast windup charge orb
    chargeOrb.visible = casting;
    if (casting) {
      const elIdx = abilityToElementIndex(tick.castAbility, mask);
      chargeMat.color.copy(getElementEmissive(elIdx));
      const s = 0.45 + tick.castProgress * 1.15;
      chargeOrb.scale.setScalar(s);
      chargeOrb.rotation.y = timeSec * 8.0;
      chargeOrb.rotation.x = timeSec * 5.0;
    }

    // Orbiting elemental crystal shards
    const orbitSpeed = isDashing ? 4.8 : casting ? 3.8 : 1.7;
    for (const c of crystalMeshes) {
      const a = c.baseAngle + timeSec * orbitSpeed;
      const r = isAvatar ? 0.86 : 0.74;
      c.mesh.position.set(Math.cos(a) * r, Math.sin(a * 2.0 + timeSec * 2.5) * 0.12, Math.sin(a) * r);
      c.mesh.rotation.y = -a;
      c.mesh.rotation.z = 0.25;
      c.mesh.visible = alive;
    }

    if (avatarHalo) {
      avatarHalo.visible = alive;
      avatarHalo.rotation.z = timeSec * 1.4;
      // Cycle prismatic hue subtly
      const h = (timeSec * 0.16) % 1;
      (avatarHalo.material as THREE.MeshStandardNodeMaterial).emissive.setHSL(h, 0.85, 0.62);
    }

    // Guard shield
    guardShield.visible = guarding;

    // Empowered & Status visuals
    const empowered = (tick.stateFlags & STATE_FLAGS.EMPOWERED) !== 0 && alive;
    empoweredRing.visible = empowered;
    if (empowered) {
      empoweredRing.rotation.z = timeSec * 2.2;
      empoweredRing.scale.setScalar(1.0 + Math.sin(timeSec * 6.0) * 0.08);
    }

    const stunned = (tick.statusBits & STATUS_BITS.STUNNED) !== 0 && alive;
    stunRing.visible = stunned;
    if (stunned) {
      stunRing.rotation.z = -timeSec * 4.5;
    }

    const ignited = (tick.statusBits & STATUS_BITS.IGNITED) !== 0 && alive;
    const wet = (tick.statusBits & (STATUS_BITS.WET | STATUS_BITS.CHILLED)) !== 0 && alive;
    const armored = (tick.statusBits & STATUS_BITS.ARMORED) !== 0 && alive;
    if (ignited) {
      statusAura.visible = true;
      statusAuraShader.uColor.value.setHex(0xff6b2b);
      statusAuraShader.uOpacity.value = 0.55;
    } else if (wet) {
      statusAura.visible = true;
      statusAuraShader.uColor.value.setHex(0x22d3ee);
      statusAuraShader.uOpacity.value = 0.48;
    } else if (armored) {
      statusAura.visible = true;
      statusAuraShader.uColor.value.setHex(0xd4af37);
      statusAuraShader.uOpacity.value = 0.42;
    } else {
      statusAura.visible = false;
    }
  };

  const dispose = () => {
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  };

  return { slot: header.slot, root, update, dispose };
}
