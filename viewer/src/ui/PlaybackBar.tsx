import React, { useRef } from 'react';
import {
  Brain,
  Camera,
  Download,
  Eye,
  Film,
  Pause,
  Play,
  SkipBack,
  SkipForward,
  Upload,
} from 'lucide-react';
import { REACTION_META } from '../replay/constants';
import type { KxrReplay, ReplayEvent } from '../replay/types';
import type { CameraMode } from '../scene/SpectatorEngine';

interface PlaybackBarProps {
  replay: KxrReplay;
  timeSec: number;
  playing: boolean;
  speed: number;
  aiBrainMode: boolean;
  cameraMode: CameraMode;
  backendName: string;
  selectedPresetId: string;
  presets: { id: string; label: string }[];
  exportProgress: number | null;
  onTogglePlay: () => void;
  onStepFrame: (delta: number) => void;
  onSeek: (timeSec: number) => void;
  onChangeSpeed: (speed: number) => void;
  onToggleAiBrain: () => void;
  onToggleCamera: () => void;
  onSelectPreset: (id: string) => void;
  onUploadFile: (file: File) => void;
  onExportMp4: () => void;
}

const SPEEDS = [0.25, 0.5, 1, 2];

function eventTickColor(ev: ReplayEvent): string | null {
  if (ev.type === 'reaction') return REACTION_META[ev.reaction_id]?.color ?? '#fb923c';
  if (ev.type === 'feint_cancel') return '#e879f9';
  if (ev.type === 'shrine_capture') return '#fde047';
  if (ev.type === 'ko') return '#ef4444';
  if (ev.type === 'pillar_spawn') return '#4ade80';
  return null;
}

function eventTickTitle(ev: ReplayEvent, tickHz: number): string {
  const ts = `${(ev.tick / tickHz).toFixed(1)}s`;
  if (ev.type === 'reaction') {
    return `${ts} — ${REACTION_META[ev.reaction_id]?.label ?? 'REACTION'}`;
  }
  return `${ts} — ${ev.type.replace('_', ' ').toUpperCase()}`;
}

export const PlaybackBar: React.FC<PlaybackBarProps> = ({
  replay,
  timeSec,
  playing,
  speed,
  aiBrainMode,
  cameraMode,
  backendName,
  selectedPresetId,
  presets,
  exportProgress,
  onTogglePlay,
  onStepFrame,
  onSeek,
  onChangeSpeed,
  onToggleAiBrain,
  onToggleCamera,
  onSelectPreset,
  onUploadFile,
  onExportMp4,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const progressPct = replay.durationSec > 0 ? Math.max(0, Math.min(100, (timeSec / replay.durationSec) * 100)) : 0;
  const tickHz = replay.header.tick_hz || 20;

  const handleScrub = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(u * replay.durationSec);
  };

  return (
    <div className="glass-panel playback-dock hud-interactive">
      <div
        className="scrubber-wrap"
        onMouseDown={(e) => {
          handleScrub(e);
          const target = e.currentTarget;
          const onMove = (ev: MouseEvent) => {
            const rect = target.getBoundingClientRect();
            const u = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
            onSeek(u * replay.durationSec);
          };
          const onUp = () => {
            window.removeEventListener('mousemove', onMove);
            window.removeEventListener('mouseup', onUp);
          };
          window.addEventListener('mousemove', onMove);
          window.addEventListener('mouseup', onUp);
        }}
      >
        <div className="scrubber-track">
          <div className="scrubber-fill" style={{ width: `${progressPct}%` }} />
          {replay.header.events.map((ev, idx) => {
            const col = eventTickColor(ev);
            if (!col || replay.durationSec <= 0) return null;
            const leftPct = Math.max(0, Math.min(100, (ev.tick / tickHz / replay.durationSec) * 100));
            return (
              <div
                key={`${ev.tick}-${ev.type}-${idx}`}
                className="event-tick"
                style={{ left: `${leftPct}%`, backgroundColor: col }}
                title={eventTickTitle(ev, tickHz)}
              />
            );
          })}
          <div className="scrubber-thumb" style={{ left: `${progressPct}%` }} />
        </div>
      </div>

      <div className="controls-row">
        <div className="btn-group">
          <button className="hud-btn primary" onClick={onTogglePlay} title="Play / Pause (Space)">
            {playing ? <Pause size={14} /> : <Play size={14} />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button className="hud-btn" onClick={() => onStepFrame(-1)} title="Previous tick (Left)">
            <SkipBack size={13} />
          </button>
          <button className="hud-btn" onClick={() => onStepFrame(1)} title="Next tick (Right)">
            <SkipForward size={13} />
          </button>
          <div className="btn-group" style={{ marginLeft: 4 }}>
            {SPEEDS.map((s) => (
              <button
                key={s}
                className={`hud-btn ${speed === s ? 'active' : ''}`}
                style={{ padding: '0 7px', fontFamily: 'var(--font-mono)', fontSize: 11 }}
                onClick={() => onChangeSpeed(s)}
              >
                {s}x
              </button>
            ))}
          </div>
        </div>

        <div className="btn-group">
          <button
            className={`hud-btn ${aiBrainMode ? 'active' : ''}`}
            onClick={onToggleAiBrain}
            title="Toggle Cinematic / AI Brain HUD (B)"
          >
            {aiBrainMode ? <Brain size={14} /> : <Eye size={14} />}
            {aiBrainMode ? 'AI Brain' : 'Cinematic'}
          </button>
          <button
            className={`hud-btn ${cameraMode === 'orbit' ? 'active' : ''}`}
            onClick={onToggleCamera}
            title="Toggle Broadcast / Free Orbit Camera (C)"
          >
            <Camera size={14} />
            {cameraMode === 'broadcast' ? 'Broadcast' : 'Free Orbit'}
          </button>
        </div>

        <div className="btn-group">
          <select
            className="hud-select"
            value={selectedPresetId}
            onChange={(e) => onSelectPreset(e.target.value)}
            aria-label="Select match replay"
          >
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            {selectedPresetId === 'custom' && <option value="custom">Loaded: {replay.name}</option>}
          </select>

          <input
            ref={fileInputRef}
            type="file"
            accept=".kxr"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onUploadFile(f);
              e.target.value = '';
            }}
          />
          <button className="hud-btn" onClick={() => fileInputRef.current?.click()} title="Load .kxr replay file">
            <Upload size={13} />
            .kxr
          </button>

          <button
            className="hud-btn"
            onClick={onExportMp4}
            disabled={exportProgress !== null}
            title="Export deterministic MP4 clip (WebCodecs + Mediabunny)"
          >
            {exportProgress !== null ? <Film size={13} /> : <Download size={13} />}
            {exportProgress !== null ? `${Math.round(exportProgress * 100)}%` : 'MP4'}
          </button>

          <span className="backend-chip" title="Active Three.js Renderer Backend">
            {backendName}
          </span>
        </div>
      </div>
    </div>
  );
};
