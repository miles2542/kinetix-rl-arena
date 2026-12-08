import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { exportReplayToMp4, isWebCodecsSupported, triggerBlobDownload } from './export/mp4Exporter';
import { decodeKxr } from './replay/decoder';
import { interpolateReplay } from './replay/interpolate';
import { BUILTIN_REPLAYS } from './replay/synthetic';
import type { InterpolatedState, KxrReplay } from './replay/types';
import { SpectatorEngine, type CameraMode } from './scene/SpectatorEngine';
import { AiBrainPanel } from './ui/AiBrainPanel';
import { EventCallouts } from './ui/EventCallouts';
import { PlaybackBar } from './ui/PlaybackBar';
import { TopFighterHud } from './ui/TopFighterHud';

function getInitialQueryParams(): { time: number | null; aiBrain: boolean; paused: boolean; preset: string | null } {
  const params = new URLSearchParams(window.location.search);
  const tRaw = params.get('t');
  const tNum = tRaw !== null ? Number(tRaw) : null;
  return {
    time: tNum !== null && Number.isFinite(tNum) ? tNum : null,
    aiBrain: params.get('brain') === '1' || params.get('mode') === 'brain',
    paused: params.get('paused') === '1',
    preset: params.get('preset'),
  };
}

export const App: React.FC = () => {
  const initParams = useMemo(() => getInitialQueryParams(), []);

  const [selectedPresetId, setSelectedPresetId] = useState<string>(
    initParams.preset && BUILTIN_REPLAYS.some((p) => p.id === initParams.preset)
      ? initParams.preset
      : BUILTIN_REPLAYS[0].id
  );
  const [replay, setReplay] = useState<KxrReplay>(() => {
    const entry = BUILTIN_REPLAYS.find((p) => p.id === selectedPresetId) ?? BUILTIN_REPLAYS[0];
    return entry.build();
  });

  const [playing, setPlaying] = useState(!initParams.paused);
  const [speed, setSpeed] = useState(1);
  const [aiBrainMode, setAiBrainMode] = useState(initParams.aiBrain);
  const [cameraMode, setCameraMode] = useState<CameraMode>('broadcast');
  const [backendName, setBackendName] = useState<string>('Init...');
  const [dragActive, setDragActive] = useState(false);
  const [exportProgress, setExportProgress] = useState<number | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const initialTime = initParams.time !== null ? Math.max(0, Math.min(initParams.time, replay.durationSec)) : 0;
  const [hudState, setHudState] = useState<InterpolatedState>(() => interpolateReplay(replay, initialTime));

  const viewportRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SpectatorEngine | null>(null);
  const timeRef = useRef<number>(initialTime);
  const playingRef = useRef<boolean>(playing);
  const speedRef = useRef<number>(speed);
  const replayRef = useRef<KxrReplay>(replay);
  const exportActiveRef = useRef<boolean>(false);

  playingRef.current = playing;
  speedRef.current = speed;
  replayRef.current = replay;

  const showNotice = useCallback((msg: string) => {
    setNotice(msg);
    setTimeout(() => setNotice((prev) => (prev === msg ? null : prev)), 4500);
  }, []);

  // Initialize Three.js WebGPURenderer + RAF playback loop
  useEffect(() => {
    const container = viewportRef.current;
    if (!container) return;

    const engine = new SpectatorEngine(container, {
      onBackendReady: (name) => setBackendName(name),
    });
    engineRef.current = engine;

    let rafId = 0;
    let lastNow = performance.now();
    let lastHudSync = 0;
    let cancelled = false;

    engine
      .init()
      .then(() => {
        if (cancelled) return;
        engine.setReplay(replayRef.current);
        engine.setAiBrainMode(aiBrainMode);
        engine.setCameraMode(cameraMode);
        const initialSnap = engine.renderAtTime(timeRef.current, true);
        if (initialSnap) setHudState(initialSnap);

        const loop = (now: number) => {
          if (cancelled) return;
          const dt = Math.min(0.1, (now - lastNow) / 1000);
          lastNow = now;

          if (!exportActiveRef.current) {
            const rep = replayRef.current;
            if (playingRef.current && rep.durationSec > 0) {
              timeRef.current += dt * speedRef.current;
              if (timeRef.current >= rep.durationSec) {
                timeRef.current = 0;
              }
            }

            const st = engine.renderAtTime(timeRef.current, false);
            if (st && now - lastHudSync >= 33) {
              lastHudSync = now;
              setHudState(st);
            }
          }

          rafId = requestAnimationFrame(loop);
        };
        rafId = requestAnimationFrame(loop);
      })
      .catch((err) => {
        console.error('SpectatorEngine init failed:', err);
        setBackendName('Error');
        showNotice(`Renderer init failed: ${err instanceof Error ? err.message : String(err)}`);
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      engine.dispose();
      engineRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Sync replay changes into engine
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    engine.setReplay(replay);
    const snap = engine.renderAtTime(timeRef.current, true);
    if (snap) setHudState(snap);
  }, [replay]);

  // Sync mode toggles into engine
  useEffect(() => {
    engineRef.current?.setAiBrainMode(aiBrainMode);
    const snap = engineRef.current?.renderAtTime(timeRef.current, false);
    if (snap) setHudState(snap);
  }, [aiBrainMode]);

  useEffect(() => {
    engineRef.current?.setCameraMode(cameraMode);
  }, [cameraMode]);

  const handleSeek = useCallback((t: number) => {
    const clamped = Math.max(0, Math.min(t, replayRef.current.durationSec));
    timeRef.current = clamped;
    const snap = engineRef.current?.renderAtTime(clamped, false);
    if (snap) setHudState(snap);
    else setHudState(interpolateReplay(replayRef.current, clamped));
  }, []);

  const handleStepFrame = useCallback(
    (delta: number) => {
      setPlaying(false);
      const step = 1 / Math.max(1, replayRef.current.header.tick_hz || 20);
      handleSeek(timeRef.current + delta * step);
    },
    [handleSeek]
  );

  const handleSelectPreset = useCallback((id: string) => {
    const entry = BUILTIN_REPLAYS.find((p) => p.id === id);
    if (!entry) return;
    setSelectedPresetId(id);
    timeRef.current = 0;
    const next = entry.build();
    setReplay(next);
    setPlaying(true);
  }, []);

  const handleLoadFile = useCallback(
    async (file: File) => {
      try {
        const buf = await file.arrayBuffer();
        const decoded = decodeKxr(buf, file.name);
        timeRef.current = 0;
        setSelectedPresetId('custom');
        setReplay(decoded);
        setPlaying(true);
        showNotice(`Loaded ${file.name} (${decoded.frames.length} ticks, ${(decoded.byteLength / 1024).toFixed(1)} KB)`);
      } catch (err) {
        showNotice(`Failed to decode .kxr: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [showNotice]
  );

  const handleExportMp4 = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine || exportActiveRef.current) return;
    if (!isWebCodecsSupported()) {
      showNotice('MP4 export requires WebCodecs (VideoEncoder). Open in Chrome/Edge 94+.');
      return;
    }

    const wasPlaying = playingRef.current;
    const savedTime = timeRef.current;
    setPlaying(false);
    exportActiveRef.current = true;
    setExportProgress(0);

    try {
      const blob = await exportReplayToMp4(engine, replayRef.current, {
        fps: 30,
        bitrate: 6_000_000,
        onProgress: (ratio) => setExportProgress(ratio),
      });
      const baseName = replayRef.current.name.replace(/\.kxr$/i, '');
      triggerBlobDownload(blob, `${baseName}.mp4`);
      showNotice(`Exported ${baseName}.mp4 (${(blob.size / (1024 * 1024)).toFixed(2)} MB)`);
    } catch (err) {
      showNotice(`MP4 export failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      exportActiveRef.current = false;
      setExportProgress(null);
      timeRef.current = savedTime;
      engine.renderAtTime(savedTime, true);
      setPlaying(wasPlaying);
    }
  }, [showNotice]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        handleStepFrame(-1);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        handleStepFrame(1);
      } else if (e.key === 'b' || e.key === 'B') {
        setAiBrainMode((v) => !v);
      } else if (e.key === 'c' || e.key === 'C') {
        setCameraMode((m) => (m === 'broadcast' ? 'orbit' : 'broadcast'));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleStepFrame]);

  return (
    <div
      className="spectator-root"
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        const file = e.dataTransfer.files?.[0];
        if (file) void handleLoadFile(file);
      }}
    >
      <div ref={viewportRef} className="viewport-canvas" />

      <div className="hud-layer">
        <TopFighterHud header={replay.header} state={hudState} />

        <EventCallouts
          events={replay.header.events}
          timeSec={hudState.timeSec}
          tickHz={replay.header.tick_hz || 20}
          aiBrainMode={aiBrainMode}
        />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {aiBrainMode && <AiBrainPanel replay={replay} state={hudState} onSeek={handleSeek} />}

          <PlaybackBar
            replay={replay}
            timeSec={hudState.timeSec}
            playing={playing}
            speed={speed}
            aiBrainMode={aiBrainMode}
            cameraMode={cameraMode}
            backendName={backendName}
            selectedPresetId={selectedPresetId}
            presets={BUILTIN_REPLAYS.map((p) => ({ id: p.id, label: p.label }))}
            exportProgress={exportProgress}
            onTogglePlay={() => setPlaying((p) => !p)}
            onStepFrame={handleStepFrame}
            onSeek={handleSeek}
            onChangeSpeed={setSpeed}
            onToggleAiBrain={() => setAiBrainMode((v) => !v)}
            onToggleCamera={() => setCameraMode((m) => (m === 'broadcast' ? 'orbit' : 'broadcast'))}
            onSelectPreset={handleSelectPreset}
            onUploadFile={(f) => void handleLoadFile(f)}
            onExportMp4={() => void handleExportMp4()}
          />
        </div>
      </div>

      {dragActive && (
        <div className="drop-overlay">
          <div style={{ textAlign: 'center' }}>
            <div style={{ fontFamily: 'var(--font-display)', fontSize: 22, fontWeight: 700, color: '#67e8f9' }}>
              Drop .kxr Replay File
            </div>
            <div style={{ marginTop: 6, fontSize: 13, color: '#94a3b8' }}>
              KXR1 binary replays decode instantaneously in-browser
            </div>
          </div>
        </div>
      )}

      {notice && <div className="glass-panel toast-banner">{notice}</div>}
    </div>
  );
};
