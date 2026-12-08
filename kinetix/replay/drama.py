"""Match drama scorer for automated highlight curation and .kxr header metadata."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_drama_metrics(
    events: list[dict[str, Any]],
    team0_hp_frac: np.ndarray,
    team1_hp_frac: np.ndarray,
    winner_team: int,
    win_prob_team0: np.ndarray | None = None,
    overtime_start_tick: int = 1200,
) -> dict[str, float | int]:
    """Compute canonical drama_metrics dict matching Spec Section 3.2.

    Fields:
      - peak_winprob_swing: max single-match swing in team0 win probability (0..1)
      - comeback_hp_deficit: largest HP-fraction deficit overcome by the eventual winner (0..1)
      - reaction_combo_count: total cross-element reactions triggered
      - feint_bait_count: total reactive feint-cancels executed
      - overtime_ticks: ticks elapsed during overtime storm
      - composite_drama_score: bounded [0, 1] highlight score
    """
    n_ticks = int(len(team0_hp_frac))
    if win_prob_team0 is not None and len(win_prob_team0) > 1:
        wp = np.asarray(win_prob_team0, dtype=np.float32)
        peak_winprob_swing = float(np.clip(np.max(wp) - np.min(wp), 0.0, 1.0))
    elif n_ticks > 1:
        # Heuristic proxy from HP advantage when critic telemetry is absent
        hp_diff = np.asarray(team0_hp_frac, dtype=np.float32) - np.asarray(
            team1_hp_frac, dtype=np.float32
        )
        wp_proxy = 1.0 / (1.0 + np.exp(-4.0 * hp_diff))
        peak_winprob_swing = float(np.clip(np.max(wp_proxy) - np.min(wp_proxy), 0.0, 1.0))
    else:
        peak_winprob_swing = 0.0

    if n_ticks > 0 and winner_team in (0, 1):
        t0 = np.asarray(team0_hp_frac, dtype=np.float32)
        t1 = np.asarray(team1_hp_frac, dtype=np.float32)
        deficit = (t1 - t0) if winner_team == 0 else (t0 - t1)
        comeback_hp_deficit = float(np.clip(np.max(deficit), 0.0, 1.0))
    else:
        comeback_hp_deficit = 0.0

    reaction_combo_count = sum(1 for e in events if e.get("type") == "reaction")
    feint_bait_count = sum(1 for e in events if e.get("type") == "feint_cancel")
    overtime_ticks = max(0, n_ticks - int(overtime_start_tick))

    # Weighted composite score in [0, 1]
    rx_term = min(1.0, reaction_combo_count / 6.0)
    feint_term = min(1.0, feint_bait_count / 4.0)
    ot_term = min(1.0, overtime_ticks / 200.0)
    composite = (
        0.30 * peak_winprob_swing
        + 0.25 * comeback_hp_deficit
        + 0.25 * rx_term
        + 0.12 * feint_term
        + 0.08 * ot_term
    )
    return {
        "peak_winprob_swing": round(peak_winprob_swing, 4),
        "comeback_hp_deficit": round(comeback_hp_deficit, 4),
        "reaction_combo_count": int(reaction_combo_count),
        "feint_bait_count": int(feint_bait_count),
        "overtime_ticks": int(overtime_ticks),
        "composite_drama_score": round(float(np.clip(composite, 0.0, 1.0)), 4),
    }
