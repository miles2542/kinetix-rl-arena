import * as THREE from 'three/webgpu';
import {
  abs,
  add,
  atan,
  clamp,
  color,
  cos,
  dot,
  float,
  fwidth,
  length,
  max,
  mix,
  mul,
  normalView,
  positionLocal,
  positionViewDirection,
  pow,
  sin,
  smoothstep,
  sub,
  time,
  uniform,
  vec2,
} from 'three/tsl';

/**
 * Low-amplitude irregular multi-angle basalt grain (non-periodic feel, no checkerboard).
 */
function stoneNoise(p: ReturnType<typeof vec2>) {
  const a = sin(add(mul(p.x, 0.73), mul(p.y, 1.31)));
  const b = cos(sub(mul(p.x, 1.61), mul(p.y, 0.47)));
  const c = sin(add(mul(p.x, 2.37), mul(p.y, 2.89))).mul(0.45);
  const d = cos(add(mul(p.x, -1.19), mul(p.y, 3.13))).mul(0.35);
  return clamp(add(mul(add(add(a, b), add(c, d)), 0.16), 0.5), float(0.0), float(1.0));
}

/**
 * Carved obsidian octagonal temple floor with fwidth-antialiased SDF etched
 * metallic tactical rings, 8-fold radial runes, and stone micro-roughness variation.
 */
export function createArenaFloorMaterial(arenaRadius: number): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0x151b2a,
    roughness: 0.54,
    metalness: 0.08,
  });

  const xz = positionLocal.xz;
  const r = length(xz);
  const angle = atan(xz.y, xz.x);

  // Micro-stone variation
  const n = stoneNoise(xz.mul(0.55));
  const fineN = stoneNoise(xz.mul(2.1));

  // SDF etched tactical rings: Shrine (2.45m), Mid (6.0m), Plinth orbit (8.6m), Outer border (14.4m)
  const ringDist = (targetR: number, halfWidth: number) => {
    const d = abs(sub(r, float(targetR)));
    const fw = max(fwidth(d), float(0.015));
    return sub(float(1.0), smoothstep(sub(float(halfWidth), fw), add(float(halfWidth), fw), d));
  };

  const rShrine = ringDist(2.48, 0.065);
  const rMid = ringDist(6.0, 0.045);
  const rPlinth = ringDist(8.6, 0.055);
  const rOuter = ringDist(arenaRadius - 1.45, 0.09);

  // Subtle 8-fold radial sanctum lines (between R=2.7m and R=14.3m)
  const sector = abs(sin(mul(angle, float(4.0))));
  const radialBand = sub(float(1.0), smoothstep(float(0.008), float(0.028), sector));
  const radialMask = smoothstep(float(2.6), float(3.1), r).mul(
    sub(float(1.0), smoothstep(float(arenaRadius - 1.7), float(arenaRadius - 1.4), r))
  );
  const radialLines = radialBand.mul(radialMask).mul(0.55);

  const ringMask = clamp(add(add(rShrine, rMid), add(rPlinth, add(rOuter, radialLines))), float(0.0), float(1.0));

  // Subtle concentric stone tile darkening near rim
  const rimVignette = smoothstep(float(arenaRadius - 0.5), float(2.0), r);
  const baseStone = mix(color(0x111726), color(0x1d263b), clamp(add(mul(n, 0.35), mul(rimVignette, 0.55)), 0.0, 1.0));
  const metallicEtch = color(0x9fb0cf);

  mat.colorNode = mix(baseStone, metallicEtch, mul(ringMask, 0.72));
  mat.roughnessNode = mix(
    clamp(add(float(0.58), mul(fineN, 0.14)), 0.52, 0.76),
    float(0.24),
    ringMask
  );
  mat.metalnessNode = mix(float(0.05), float(0.72), ringMask);

  // Subtle bioluminescent teal-gold emissive pulse inside the shrine & outer grooves
  const pulse = add(float(0.75), mul(sin(mul(time, float(1.8))), float(0.25)));
  const shrineGlow = mul(rShrine, mul(pulse, float(0.65)));
  const outerGlow = mul(rOuter, float(0.22));
  const ringEmissive = add(
    mul(color(0x22d3ee), shrineGlow),
    mul(color(0xd4af37), add(outerGlow, mul(rPlinth, 0.14)))
  );
  mat.emissiveNode = ringEmissive;

  return mat;
}

/**
 * Carved dark basalt for monoliths, plinths, and bevel rims.
 */
export function createBasaltMaterial(tintHex = 0x1a2235): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: tintHex,
    roughness: 0.55,
    metalness: 0.07,
  });

  const p = positionLocal;
  const strata = stoneNoise(vec2(add(p.x, p.z).mul(0.9), mul(p.y, 1.8)));
  mat.colorNode = mix(color(tintHex), color(0x27324a), mul(strata, 0.35));
  mat.roughnessNode = clamp(add(float(0.44), mul(strata, 0.22)), 0.35, 0.72);

  return mat;
}

/**
 * Dynamic Earthen Pillar material with live fracture glow controlled by uDamage (0..1).
 */
export function createDynPillarMaterial() {
  const uDamage = uniform(0.0);
  const uAccent = uniform(new THREE.Color(0x4ade80));

  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0x262e3d,
    roughness: 0.6,
    metalness: 0.08,
  });

  const p = positionLocal;
  const crackPattern = abs(sin(add(mul(p.x, 7.5), mul(p.y, 6.2))).add(cos(sub(mul(p.z, 8.1), mul(p.y, 5.4)))));
  const crackLine = sub(float(1.0), smoothstep(float(0.04), float(0.18), crackPattern));
  const glow = mul(crackLine, add(float(0.25), mul(uDamage, float(2.2))));

  mat.colorNode = mix(color(0x232b3a), color(0x3a4254), mul(crackLine, 0.3));
  mat.emissiveNode = mul(uAccent, glow);

  return { mat, uDamage, uAccent };
}

/**
 * Fresnel energy shield / guard arc / holographic barrier material.
 * Clamped fresnel base before pow() prevents any NaN bloom spikes.
 */
export function createFresnelEnergyMaterial(hexColor: number, opacity = 0.72) {
  const uColor = uniform(new THREE.Color(hexColor));
  const uOpacity = uniform(opacity);

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthTest: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });

  const ndv = clamp(abs(dot(normalView, positionViewDirection)), float(0.0), float(1.0));
  const fresnel = pow(max(sub(float(1.0), ndv), float(0.001)), float(2.6));
  const scanBand = add(float(0.55), mul(sin(sub(mul(positionLocal.y, 8.0), mul(time, 5.5))), float(0.45)));
  const intensity = add(mul(fresnel, float(1.85)), mul(scanBand, float(0.28)));

  mat.colorNode = mul(uColor, intensity);
  mat.opacityNode = clamp(mul(intensity, uOpacity), float(0.0), float(0.95));

  return { mat, uColor, uOpacity };
}

/**
 * Overtime Storm pulsing perimeter cylinder barrier.
 */
export function createStormMaterial() {
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthTest: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });

  const p = positionLocal;
  const angle = atan(p.z, p.x);
  const wave = add(
    mul(sin(add(mul(angle, 16.0), mul(time, 3.2))), float(0.5)),
    mul(cos(sub(mul(p.y, 3.5), mul(time, 4.5))), float(0.5))
  );
  const heightFade = sub(float(1.0), smoothstep(float(0.2), float(3.8), p.y));
  const baseRing = sub(float(1.0), smoothstep(float(0.0), float(0.45), p.y));
  const intensity = add(mul(heightFade, add(float(0.45), mul(wave, float(0.28)))), mul(baseRing, float(1.4)));

  mat.colorNode = mix(color(0xff3b1f), color(0xff9b3d), clamp(baseRing, 0.0, 1.0)).mul(float(1.65));
  mat.opacityNode = clamp(mul(intensity, float(0.65)), float(0.0), float(0.9));

  return mat;
}

/**
 * Cracked glowing Molten Lava pool material (Magma Fracture).
 */
export function createMoltenMaterial(): THREE.MeshBasicNodeMaterial {
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const xz = positionLocal.xz;
  const r = length(xz);
  const edgeFade = sub(float(1.0), smoothstep(float(0.62), float(1.0), r));

  // Domain-warped fissure field
  const warpX = add(xz.x, mul(sin(add(mul(xz.y, 4.2), mul(time, 1.3))), float(0.22)));
  const warpZ = add(xz.y, mul(cos(sub(mul(xz.x, 4.5), mul(time, 1.1))), float(0.22)));
  const cell = abs(sin(mul(warpX, 5.8)).add(cos(mul(warpZ, 5.4))));
  const fissure = sub(float(1.0), smoothstep(float(0.05), float(0.42), cell));

  const crust = color(0x211310);
  const lava = mix(color(0xff5a1f), color(0xfde047), clamp(mul(fissure, 1.3), 0.0, 1.0));
  mat.colorNode = mix(crust, mul(lava, float(2.2)), fissure);
  mat.opacityNode = mul(edgeFade, float(0.92));

  return mat;
}

/**
 * Soft drifting volumetric cloud material for Steam Veil and Mist Prison.
 */
export function createCloudZoneMaterial(hexColor: number, baseOpacity: number): THREE.MeshBasicNodeMaterial {
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const xz = positionLocal.xz;
  const r = length(xz);
  const radialFade = sub(float(1.0), smoothstep(float(0.35), float(1.0), r));
  const swirl = stoneNoise(vec2(add(mul(xz.x, 2.4), mul(time, 0.55)), sub(mul(xz.y, 2.4), mul(time, 0.42))));
  const alpha = mul(radialFade, clamp(add(float(0.4), mul(swirl, float(0.65))), 0.0, 1.0));

  mat.colorNode = color(hexColor).mul(add(float(0.85), mul(swirl, float(0.35))));
  mat.opacityNode = mul(alpha, float(baseOpacity));

  return mat;
}
