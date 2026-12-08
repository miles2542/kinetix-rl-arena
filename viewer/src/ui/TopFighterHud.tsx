import React from 'react';
import { STATE_FLAGS, STATUS_BITS, VERB_NAMES, elementMaskToList } from '../replay/constants';
import type { FighterHeader, FighterTick, InterpolatedState, KxrHeader } from '../replay/types';

interface TopFighterHudProps {
  header: KxrHeader;
  state: InterpolatedState;
}

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const tenths = Math.floor((sec - Math.floor(sec)) * 10);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${tenths}`;
}

function FighterCard({
  meta,
  tick,
  align,
}: {
  meta: FighterHeader;
  tick: FighterTick;
  align: 'team0' | 'team1';
}) {
  const elems = elementMaskToList(meta.element_mask);
  const hpPct = tick.maxHp > 0 ? Math.max(0, Math.min(100, (tick.hp / tick.maxHp) * 100)) : 0;
  const energyPct = Math.max(0, Math.min(100, tick.energy));
  const alive = (tick.stateFlags & STATE_FLAGS.ALIVE) !== 0;
  const empowered = (tick.stateFlags & STATE_FLAGS.EMPOWERED) !== 0;
  const guarding = (tick.stateFlags & STATE_FLAGS.GUARDING) !== 0;
  const airborne = (tick.stateFlags & STATE_FLAGS.AIRBORNE) !== 0;

  const chips: { label: string; bg: string; color: string }[] = [];
  if (!alive) chips.push({ label: 'KO', bg: 'rgba(239,68,68,0.28)', color: '#fca5a5' });
  if (empowered) chips.push({ label: 'EMPOWERED', bg: 'rgba(234,179,8,0.26)', color: '#fde047' });
  if (guarding) chips.push({ label: 'GUARD', bg: 'rgba(56,232,255,0.22)', color: '#67e8f9' });
  if (airborne) chips.push({ label: 'AIRBORNE', bg: 'rgba(196,181,253,0.22)', color: '#ddd6fe' });
  if (tick.statusBits & STATUS_BITS.IGNITED)
    chips.push({ label: 'IGNITED', bg: 'rgba(255,107,43,0.28)', color: '#fdba74' });
  if (tick.statusBits & STATUS_BITS.WET)
    chips.push({ label: 'WET', bg: 'rgba(34,211,238,0.24)', color: '#67e8f9' });
  if (tick.statusBits & STATUS_BITS.STUNNED)
    chips.push({ label: 'STUNNED', bg: 'rgba(56,189,248,0.32)', color: '#bae6fd' });
  if (tick.statusBits & STATUS_BITS.ARMORED)
    chips.push({ label: 'ARMOR', bg: 'rgba(74,222,128,0.24)', color: '#86efac' });

  const hpGradient =
    align === 'team0'
      ? 'linear-gradient(90deg, #ea580c 0%, #fb923c 100%)'
      : 'linear-gradient(90deg, #0284c7 0%, #38bdf8 100%)';

  return (
    <div className={`glass-panel fighter-card ${align}`}>
      <div className="fighter-header">
        <div className="fighter-title">
          <div className="elem-gems">
            {elems.map((el) => (
              <span
                key={el.index}
                className="elem-gem"
                style={{ backgroundColor: el.hex, color: el.hex }}
                title={el.name}
              />
            ))}
          </div>
          <span>{meta.loadout_name}</span>
        </div>
        <span className="fighter-elo">
          {meta.policy_id ? `${meta.policy_id.slice(0, 14)} · ` : ''}
          {Math.round(meta.policy_elo)}
        </span>
      </div>

      <div className="bar-row">
        <div className="bar-meta">
          <span>
            HP <strong>{Math.ceil(tick.hp)}</strong>/{Math.round(tick.maxHp)}
          </span>
          <span>
            {tick.castAbility > 0 ? `CAST: ${VERB_NAMES[tick.castAbility] ?? ''}` : `EN ${Math.round(tick.energy)}`}
          </span>
        </div>
        <div className="bar-track">
          <div className="bar-fill" style={{ width: `${hpPct}%`, background: hpGradient }} />
        </div>
        <div className="bar-track energy">
          <div
            className="bar-fill"
            style={{
              width: `${energyPct}%`,
              background: 'linear-gradient(90deg, #0ea5e9 0%, #67e8f9 100%)',
            }}
          />
        </div>
      </div>

      <div className="cd-row">
        <div className="cd-pips">
          <span className={`cd-pill ${tick.dashCdTicks === 0 ? 'ready' : 'cooling'}`}>
            DASH {tick.dashCdTicks === 0 ? 'RDY' : `${(tick.dashCdTicks / 20).toFixed(1)}s`}
          </span>
          <span className={`cd-pill ${tick.guardCdTicks === 0 ? 'ready' : 'cooling'}`}>
            GRD {tick.guardCdTicks === 0 ? 'RDY' : `${(tick.guardCdTicks / 20).toFixed(1)}s`}
          </span>
        </div>
        <div className="status-chips">
          {chips.slice(0, 3).map((c) => (
            <span key={c.label} className="status-chip" style={{ background: c.bg, color: c.color }}>
              {c.label}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

export const TopFighterHud: React.FC<TopFighterHudProps> = ({ header, state }) => {
  const team0Fighters = header.fighters.filter((f) => f.active && f.team === 0);
  const team1Fighters = header.fighters.filter((f) => f.active && f.team === 1);
  const obj = state.objective;

  let objClass = 'objective-badge';
  let objText = `SHRINE IN ${Math.ceil(obj.shrineRespawnTicks / Math.max(1, header.tick_hz))}s`;
  if (obj.stormActive) {
    objClass += ' storm';
    objText = `STORM R=${obj.stormRadius.toFixed(1)}m`;
  } else if (obj.shrineActive) {
    objClass += ' shrine';
    objText =
      obj.shrineProgress > 0.02
        ? `SHRINE ${Math.round(obj.shrineProgress * 100)}%`
        : 'SHRINE ACTIVE';
  }

  return (
    <div className="top-hud">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {team0Fighters.map((fh) => {
          const ft = state.fighters[fh.slot];
          return ft ? <FighterCard key={fh.slot} meta={fh} tick={ft} align="team0" /> : null;
        })}
      </div>

      <div className="glass-panel center-pill">
        <div className="clock-display">{formatClock(state.timeSec)}</div>
        <div className={objClass}>{objText}</div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {team1Fighters.map((fh) => {
          const ft = state.fighters[fh.slot];
          return ft ? <FighterCard key={fh.slot} meta={fh} tick={ft} align="team1" /> : null;
        })}
      </div>
    </div>
  );
};
