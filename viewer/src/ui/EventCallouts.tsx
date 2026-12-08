import React from 'react';
import { REACTION_META } from '../replay/constants';
import type { ReplayEvent } from '../replay/types';

interface EventCalloutsProps {
  events: ReplayEvent[];
  timeSec: number;
  tickHz: number;
  aiBrainMode: boolean;
}

interface CalloutItem {
  key: string;
  label: string;
  color: string;
  opacity: number;
}

export const EventCallouts: React.FC<EventCalloutsProps> = ({
  events,
  timeSec,
  tickHz,
  aiBrainMode,
}) => {
  const active: CalloutItem[] = [];
  const windowSec = 1.65;

  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    const age = timeSec - ev.tick / tickHz;
    if (age < 0 || age > windowSec) continue;

    let label: string | null = null;
    let color = '#67e8f9';

    if (ev.type === 'reaction') {
      const meta = REACTION_META[ev.reaction_id];
      label = meta ? `${meta.label}!` : 'REACTION!';
      color = meta?.color ?? '#fb923c';
    } else if (ev.type === 'feint_cancel') {
      label = aiBrainMode ? 'FEINT CANCEL (50% REFUND)' : 'FEINT CANCEL!';
      color = '#e879f9';
    } else if (ev.type === 'shrine_capture') {
      label = 'SHRINE CAPTURED!';
      color = '#fde047';
    } else if (ev.type === 'ko') {
      label = 'KNOCKOUT!';
      color = '#ff5a1f';
    } else if (aiBrainMode && ev.type === 'guard_block') {
      label = 'GUARD BLOCK';
      color = '#38e8ff';
    } else if (aiBrainMode && ev.type === 'pillar_break') {
      label = 'PILLAR SHATTERED';
      color = '#d4af37';
    }

    if (label) {
      const fade = age > windowSec - 0.35 ? (windowSec - age) / 0.35 : 1;
      active.push({
        key: `${ev.tick}-${ev.type}-${i}`,
        label,
        color,
        opacity: Math.max(0, Math.min(1, fade)),
      });
    }
  }

  if (active.length === 0) return null;

  return (
    <div className="event-callouts">
      {active.slice(-2).map((item) => (
        <div
          key={item.key}
          className="callout-badge"
          style={{ color: item.color, opacity: item.opacity }}
        >
          {item.label}
        </div>
      ))}
    </div>
  );
};
