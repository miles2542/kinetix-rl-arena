import React, { useMemo } from 'react';
import { Brain } from 'lucide-react';
import type { InterpolatedState, KxrReplay } from '../replay/types';

interface AiBrainPanelProps {
  replay: KxrReplay;
  state: InterpolatedState;
  onSeek: (timeSec: number) => void;
}

export const AiBrainPanel: React.FC<AiBrainPanelProps> = ({ replay, state, onSeek }) => {
  // Build SVG polyline for Team 0 Critic Win-Probability across all ticks
  const { linePoints, areaPoints } = useMemo(() => {
    const frames = replay.frames;
    if (!replay.hasAiTelemetry || frames.length === 0) {
      return { linePoints: '', areaPoints: '' };
    }
    const W = 290;
    const H = 56;
    const step = Math.max(1, Math.floor(frames.length / 160));
    const pts: string[] = [];
    for (let i = 0; i < frames.length; i += step) {
      const wp = frames[i].ai?.[0]?.winProb ?? 0.5;
      const x = (i / Math.max(1, frames.length - 1)) * W;
      const y = (1 - wp) * (H - 8) + 4;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    const lastWp = frames[frames.length - 1].ai?.[0]?.winProb ?? 0.5;
    pts.push(`${W},${((1 - lastWp) * (H - 8) + 4).toFixed(1)}`);
    const line = pts.join(' ');
    const area = `0,${H} ${line} ${W},${H}`;
    return { linePoints: line, areaPoints: area };
  }, [replay]);

  if (!replay.hasAiTelemetry) {
    return (
      <div className="glass-panel ai-brain-panel hud-interactive">
        <div className="ai-panel-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Brain size={14} /> AI Brain Telemetry
          </span>
        </div>
        <div style={{ fontSize: 11.5, color: '#94a3b8' }}>
          This replay has no AI telemetry block. Showing 3D LoS sightlines only.
        </div>
      </div>
    );
  }

  const ai0 = state.ai?.[0];
  const ai2 = state.ai?.[2];
  const winProb0 = ai0?.winProb ?? 0.5;
  const progressX = replay.durationSec > 0 ? (state.timeSec / replay.durationSec) * 290 : 0;

  const handleSparkClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(u * replay.durationSec);
  };

  return (
    <div className="glass-panel ai-brain-panel hud-interactive">
      <div className="ai-panel-title">
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <Brain size={14} /> AI Brain Telemetry
        </span>
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: '#f1f5f9' }}>
          P(T0) {(winProb0 * 100).toFixed(0)}%
        </span>
      </div>

      <div className="sparkline-box" onClick={handleSparkClick} title="Click to scrub Critic Win-Probability">
        <svg width="100%" height="100%" viewBox="0 0 290 56" preserveAspectRatio="none">
          <defs>
            <linearGradient id="wpGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ff7a3d" stopOpacity="0.45" />
              <stop offset="50%" stopColor="#38bdf8" stopOpacity="0.08" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.38" />
            </linearGradient>
          </defs>
          <line x1="0" y1="28" x2="290" y2="28" stroke="rgba(148,163,184,0.25)" strokeDasharray="3 3" />
          <polygon points={areaPoints} fill="url(#wpGrad)" />
          <polyline points={linePoints} fill="none" stroke="#67e8f9" strokeWidth="1.8" />
          <line x1={progressX} y1="0" x2={progressX} y2="56" stroke="#f8fafc" strokeWidth="1.4" />
        </svg>
      </div>

      <div className="entropy-grid">
        <div className="entropy-cell">
          <div className="entropy-label">
            <span>T0 Entropy</span>
            <strong style={{ color: '#fdba74' }}>{(ai0?.entropy ?? 0).toFixed(2)}</strong>
          </div>
          <div className="bar-track energy">
            <div
              className="bar-fill"
              style={{
                width: `${Math.min(100, ((ai0?.entropy ?? 0) / 2.0) * 100)}%`,
                background: 'linear-gradient(90deg, #f97316, #fde047)',
              }}
            />
          </div>
        </div>
        <div className="entropy-cell">
          <div className="entropy-label">
            <span>T1 Entropy</span>
            <strong style={{ color: '#7dd3fc' }}>{(ai2?.entropy ?? 0).toFixed(2)}</strong>
          </div>
          <div className="bar-track energy">
            <div
              className="bar-fill"
              style={{
                width: `${Math.min(100, ((ai2?.entropy ?? 0) / 2.0) * 100)}%`,
                background: 'linear-gradient(90deg, #0284c7, #67e8f9)',
              }}
            />
          </div>
        </div>
      </div>

      <div className="attn-legend">
        <span>
          <i className="legend-dot" style={{ background: '#f43f5e' }} />
          Fighter
        </span>
        <span>
          <i className="legend-dot" style={{ background: '#fb923c' }} />
          Proj
        </span>
        <span>
          <i className="legend-dot" style={{ background: '#c084fc' }} />
          Zone
        </span>
        <span>
          <i className="legend-dot" style={{ background: '#4ade80' }} />
          Cover
        </span>
        <span>
          <i className="legend-dot" style={{ background: '#38e8ff' }} />
          Shrine
        </span>
      </div>
    </div>
  );
};
