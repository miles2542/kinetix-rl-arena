import * as THREE from 'three/webgpu';
import { pass } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STATE_FLAGS } from '../replay/constants';
import { interpolateReplay } from '../replay/interpolate';
import type { InterpolatedState, KxrReplay } from '../replay/types';
import { createAiBrainOverlay, type AiBrainOverlay } from './aiBrainOverlay';
import { buildArenaVisuals, type ArenaVisuals } from './arenaBuilder';
import { createFighterRig, type FighterRig } from './fighterRig';
import { PALETTE, simToWorld } from './theme';
import { createVfxManager, type VfxManager } from './vfxManager';

export type CameraMode = 'broadcast' | 'orbit';

export interface EngineCallbacks {
  onFrameState?: (state: InterpolatedState) => void;
  onBackendReady?: (backendName: 'WebGPU' | 'WebGL2') => void;
}

export class SpectatorEngine {
  private container: HTMLElement;
  private renderer: THREE.WebGPURenderer;
  private postProcessing: THREE.PostProcessing | null = null;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;

  private arenaVisuals: ArenaVisuals | null = null;
  private fighterRigs: FighterRig[] = [];
  private vfx: VfxManager;
  private aiOverlay: AiBrainOverlay;

  private replay: KxrReplay | null = null;
  private cameraMode: CameraMode = 'broadcast';
  private aiBrainMode = false;
  private screenShakeEnabled = true;

  private camTargetSmooth = new THREE.Vector3(0, 0.8, 0);
  private camPosSmooth = new THREE.Vector3(24, 24, 24);
  private desiredTarget = new THREE.Vector3();
  private desiredPos = new THREE.Vector3();
  private tmpVec = new THREE.Vector3();

  private initialized = false;
  private disposed = false;
  private resizeObserver: ResizeObserver | null = null;
  private callbacks: EngineCallbacks;

  constructor(container: HTMLElement, callbacks: EngineCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(PALETTE.chasmBg);
    this.scene.fog = new THREE.FogExp2(PALETTE.chasmBg, 0.0115);

    const w = Math.max(container.clientWidth, 1280);
    const h = Math.max(container.clientHeight, 720);
    this.camera = new THREE.PerspectiveCamera(32, w / h, 1.0, 140.0);
    this.camera.position.set(24, 25, 24);
    this.camera.lookAt(0, 0.8, 0);

    const forceWebGL = typeof navigator === 'undefined' || !('gpu' in navigator);
    this.renderer = new THREE.WebGPURenderer({
      antialias: true,
      forceWebGL,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 18;
    this.controls.maxDistance = 68;
    this.controls.minPolarAngle = THREE.MathUtils.degToRad(32);
    this.controls.maxPolarAngle = THREE.MathUtils.degToRad(66);
    this.controls.target.set(0, 0.8, 0);
    this.controls.enabled = false;

    this.setupLighting();

    this.vfx = createVfxManager();
    this.scene.add(this.vfx.group);

    this.aiOverlay = createAiBrainOverlay();
    this.scene.add(this.aiOverlay.group);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private setupLighting(): void {
    // Slate-sky / dark-obsidian ground hemisphere fill
    const hemi = new THREE.HemisphereLight(0x8fa8d6, 0x0e1424, 0.62);
    this.scene.add(hemi);

    // Warm-white key light at ~32° elevation across carved basalt bevels
    const key = new THREE.DirectionalLight(0xfff1dc, 3.1);
    key.position.set(18, 22, 14);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.left = -21;
    key.shadow.camera.right = 21;
    key.shadow.camera.top = 21;
    key.shadow.camera.bottom = -21;
    key.shadow.camera.near = 4;
    key.shadow.camera.far = 64;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.025;
    this.scene.add(key);

    // Cool camera-side fill so shadow side of monoliths stays legible
    const fill = new THREE.DirectionalLight(0x88b4e8, 0.72);
    fill.position.set(-14, 10, 18);
    this.scene.add(fill);

    // Crisp opposing blue-white rim light for silhouette separation
    const rim = new THREE.DirectionalLight(0xaad8ff, 1.75);
    rim.position.set(-18, 16, -20);
    this.scene.add(rim);
  }

  public async init(): Promise<void> {
    if (this.initialized) return;
    await this.renderer.init();
    if (this.disposed) {
      this.renderer.dispose();
      return;
    }

    const isWebGPU = Boolean((this.renderer.backend as { isWebGPUBackend?: boolean })?.isWebGPUBackend);
    this.callbacks.onBackendReady?.(isWebGPU ? 'WebGPU' : 'WebGL2');

    try {
      const scenePass = pass(this.scene, this.camera);
      const beauty = scenePass.getTextureNode('output');
      const bloomNode = bloom(beauty, 0.22, 0.28, 0.92);
      const post = new THREE.PostProcessing(this.renderer);
      post.outputColorTransform = true;
      post.outputNode = beauty.add(bloomNode);
      this.postProcessing = post;
    } catch {
      // Clean fallback to direct rendering if PostProcessing node graph fails on an exotic driver
      this.postProcessing = null;
    }

    this.initialized = true;
    this.handleResize();
  }

  public getCanvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  public setReplay(replay: KxrReplay): void {
    this.replay = replay;

    // Rebuild arena & fighter rigs for this replay
    if (this.arenaVisuals) {
      this.scene.remove(this.arenaVisuals.group);
      this.arenaVisuals.dispose();
    }
    this.arenaVisuals = buildArenaVisuals(replay.header.arena);
    this.scene.add(this.arenaVisuals.group);

    for (const rig of this.fighterRigs) {
      this.scene.remove(rig.root);
      rig.dispose();
    }
    this.fighterRigs = replay.header.fighters.map((fh) => {
      const rig = createFighterRig(fh);
      this.scene.add(rig.root);
      return rig;
    });

    // Reset broadcast camera smoothly
    this.camTargetSmooth.set(0, 0.8, 0);
    this.camPosSmooth.set(24, 24, 24);
  }

  public setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
    this.controls.enabled = mode === 'orbit';
    if (mode === 'orbit') {
      this.controls.target.copy(this.camTargetSmooth);
      this.controls.update();
    }
  }

  public setAiBrainMode(enabled: boolean): void {
    this.aiBrainMode = enabled;
  }

  public setScreenShake(enabled: boolean): void {
    this.screenShakeEnabled = enabled;
  }

  public handleResize(): void {
    if (this.disposed) return;
    // Keep even canvas dimensions so H.264 (4:2:0) WebCodecs VideoEncoder never rejects odd sizes
    const w = Math.max(2, this.container.clientWidth & ~1);
    const h = Math.max(2, this.container.clientHeight & ~1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  /**
   * Deterministically updates and renders the scene at `timeSec`.
   * Used by both the live RAF loop and the fixed-timestep MP4 exporter.
   */
  public renderAtTime(timeSec: number, snapCamera = false): InterpolatedState | null {
    if (!this.initialized || !this.replay || this.disposed) return null;

    const state = interpolateReplay(this.replay, timeSec);
    const tickHz = this.replay.header.tick_hz || 20;

    // Update arena, fighters, VFX, AI brain overlay
    this.arenaVisuals?.update(state.timeSec, state.objective);
    for (let i = 0; i < this.fighterRigs.length; i++) {
      const ft = state.fighters[this.fighterRigs[i].slot];
      if (ft) this.fighterRigs[i].update(ft, state.timeSec);
    }

    const shake = this.vfx.update(state, this.replay.header.events, tickHz);
    this.aiOverlay.update(state, this.replay.header.arena, this.aiBrainMode);

    // Camera update
    if (this.cameraMode === 'broadcast') {
      this.updateBroadcastCamera(state, shake, snapCamera);
    } else {
      this.controls.update();
    }

    if (this.postProcessing) {
      this.postProcessing.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }

    this.callbacks.onFrameState?.(state);
    return state;
  }

  private updateBroadcastCamera(state: InterpolatedState, shake: number, snap: boolean): void {
    // Compute bounding centroid & spread of all active alive fighters + gentle pull toward Shrine
    let sumX = 0;
    let sumZ = 0;
    let count = 0;
    let maxDist = 4.0;

    for (const f of state.fighters) {
      if ((f.stateFlags & STATE_FLAGS.ACTIVE) === 0) continue;
      simToWorld(f.x, f.y, f.z, this.tmpVec);
      sumX += this.tmpVec.x;
      sumZ += this.tmpVec.z;
      count++;
    }

    if (count > 0) {
      const cx = (sumX / count) * 0.62;
      const cz = (sumZ / count) * 0.62;
      this.desiredTarget.set(cx, 0.85, cz);

      for (const f of state.fighters) {
        if ((f.stateFlags & STATE_FLAGS.ACTIVE) === 0) continue;
        simToWorld(f.x, f.y, f.z, this.tmpVec);
        const d = Math.hypot(this.tmpVec.x - cx, this.tmpVec.z - cz);
        if (d > maxDist) maxDist = d;
      }
    } else {
      this.desiredTarget.set(0, 0.85, 0);
    }

    // Isometric 45° azimuth, ~36° elevation framing that adapts smoothly to fighter spread
    const dist = Math.max(33, Math.min(48, 27 + maxDist * 1.35));
    const elev = THREE.MathUtils.degToRad(36.5);
    const azim = THREE.MathUtils.degToRad(42);
    const horiz = dist * Math.cos(elev);
    this.desiredPos.set(
      this.desiredTarget.x + Math.cos(azim) * horiz,
      this.desiredTarget.y + dist * Math.sin(elev),
      this.desiredTarget.z + Math.sin(azim) * horiz
    );

    const lerpRate = snap ? 1.0 : 0.085;
    this.camTargetSmooth.lerp(this.desiredTarget, lerpRate);
    this.camPosSmooth.lerp(this.desiredPos, lerpRate);

    this.camera.position.copy(this.camPosSmooth);
    if (this.screenShakeEnabled && shake > 0.005) {
      const t = state.timeSec * 47.0;
      this.camera.position.x += Math.sin(t) * shake;
      this.camera.position.y += Math.cos(t * 1.3) * shake * 0.7;
    }
    this.camera.lookAt(this.camTargetSmooth);
  }

  public dispose(): void {
    this.disposed = true;
    this.resizeObserver?.disconnect();
    this.controls.dispose();
    this.arenaVisuals?.dispose();
    this.fighterRigs.forEach((r) => r.dispose());
    this.vfx.dispose();
    this.aiOverlay.dispose();
    if (this.initialized) this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
