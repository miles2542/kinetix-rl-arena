"""Vectorized 15x15 empirical evaluator, Nash/Elo solvers, behavioral health metrics, and drama curator."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

from kinetix.replay.codec import KxrReplay, save_kxr
from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.rl.networks import (
    EntityAttentionActor,
    NetworkConfig,
    RLParams,
    init_actor_carry,
    sample_action,
)
from kinetix.rl.rollout import OpponentPolicyFn, rollout_to_kxr, sample_element_masks, sparring_bot_action
from kinetix.sim.config import (
    ELEM_AIR,
    ELEM_EARTH,
    ELEM_FIRE,
    ELEM_WATER,
    EVENT_CAST_RELEASE,
    EVENT_DASH,
    EVENT_FEINT_CANCEL,
    EVENT_GUARD_BLOCK,
    EVENT_HIT,
    EVENT_KO,
    EVENT_REACTION,
    EVENT_SHRINE_CAPTURE,
    MAX_FIGHTERS,
    MAX_TICKS,
    NUM_VERBS,
    REACTION_DUST_DEVIL,
    REACTION_FIRESTORM,
    REACTION_MAGMA_FRACTURE,
    REACTION_SHATTER,
    REACTION_SQUALL,
    REACTION_STEAM_VEIL,
    SHRINE_POS,
    SHRINE_RADIUS,
    VERB_DASH,
    VERB_GUARD_OR_CANCEL,
    EnvConfig,
    default_config,
    loadout_name,
)
from kinetix.sim.env import MOVE_VECS, make_element_masks_1v1, reset, step
from kinetix.sim.abilities import VERB_IS_AIMED, VERB_IS_GROUND_TARGETED
from kinetix.sim.arena import ground_height_at
from kinetix.sim.obs import build_actor_observation, compute_reference_bearing, get_action_mask
from kinetix.sim.physics import compute_los_components, safe_norm
from kinetix.sim.types import Action, ActionMask, EnvState, TickEvents

_FEINT_SUCCESS_WINDOW_TICKS: int = 10
_DEAD_SLOT_THRESHOLD: float = 0.02
_1V1_ACTIVE_MASK = (True, False, True, False)
_REACTION_ELEMENT_PAIRS: dict[int, tuple[int, int]] = {
    REACTION_STEAM_VEIL: (ELEM_FIRE, ELEM_WATER),
    REACTION_MAGMA_FRACTURE: (ELEM_FIRE, ELEM_EARTH),
    REACTION_FIRESTORM: (ELEM_FIRE, ELEM_AIR),
    REACTION_SHATTER: (ELEM_WATER, ELEM_EARTH),
    REACTION_SQUALL: (ELEM_WATER, ELEM_AIR),
    REACTION_DUST_DEVIL: (ELEM_EARTH, ELEM_AIR),
}


def _extract_actor_params(params: Any) -> Any:
    return params.actor if isinstance(params, RLParams) else params


def solve_nash_zero_sum(
    win_matrix: np.ndarray,
    *,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float, float]:
    """Solve exact two-player zero-sum Nash equilibrium via HiGHS linear programming.

    Args:
        win_matrix: Square (N, N) payoff matrix with entries in [0, 1], where
            entry (i, j) is row player i's win rate against column player j.
        tol: Feasibility/optimality tolerance passed to the LP solver.

    Returns:
        (nash_weights, game_value, exploitability) where nash_weights is float64[N]
        summing to 1.0, game_value is min_j (W^T p)_j, and exploitability is
        max(0.0, max_i (W p)_i - game_value).
    """
    w = np.asarray(win_matrix, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 1:
        raise ValueError(f"win_matrix must be square non-empty 2D array, got shape {w.shape}")

    n = w.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64), float(w[0, 0]), 0.0

    # Variables: x = [p_0, ..., p_{n-1}, v]
    # Maximize v  <=>  minimize -v
    c = np.zeros(n + 1, dtype=np.float64)
    c[n] = -1.0

    # -W^T p + v * 1 <= 0  <=>  W^T p >= v * 1
    a_ub = np.empty((n, n + 1), dtype=np.float64)
    a_ub[:, :n] = -w.T
    a_ub[:, n] = 1.0
    b_ub = np.zeros(n, dtype=np.float64)

    # sum(p) == 1
    a_eq = np.zeros((1, n + 1), dtype=np.float64)
    a_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)

    bounds = [(0.0, 1.0)] * n + [(None, None)]
    highs_tol = float(min(max(tol, 1e-12), 1e-7))
    res = scipy.optimize.linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": highs_tol,
            "dual_feasibility_tolerance": highs_tol,
        },
    )
    if not res.success:
        raise RuntimeError(f"Nash LP solver failed: {res.message}")

    p = np.asarray(res.x[:n], dtype=np.float64)
    p = np.where(p < 1e-12, 0.0, p)
    p_sum = float(np.sum(p))
    if p_sum <= 0.0:
        p = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        p = p / p_sum

    game_value = float(np.min(w.T @ p))
    exploitability = float(max(0.0, float(np.max(w @ p)) - game_value))
    return p, game_value, exploitability


def compute_bradley_terry_elo(
    win_matrix: np.ndarray,
    games_matrix: np.ndarray | None = None,
    *,
    anchor_idx: int = 0,
    anchor_elo: float = 1500.0,
    max_iter: int = 500,
    tol: float = 1e-7,
    prior_games: float = 1e-2,
) -> np.ndarray:
    """Compute Bradley-Terry Elo ratings via Minorization-Maximization fixed-point updates.

    Adds a symmetric Laplace prior (0.5 * prior_games wins and losses per pair) so
    undefeated or 0-win entries remain strictly finite and well-ordered.
    """
    w = np.asarray(win_matrix, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 1:
        raise ValueError(f"win_matrix must be square non-empty 2D array, got shape {w.shape}")

    n = w.shape[0]
    if not (0 <= anchor_idx < n):
        raise ValueError(f"anchor_idx {anchor_idx} out of range for N={n}")
    if n == 1:
        return np.array([float(anchor_elo)], dtype=np.float64)

    if games_matrix is None:
        g = np.ones((n, n), dtype=np.float64)
    else:
        g = np.asarray(games_matrix, dtype=np.float64).copy()
        if g.shape != w.shape:
            raise ValueError(f"games_matrix shape {g.shape} != win_matrix shape {w.shape}")

    np.fill_diagonal(g, 0.0)
    off_diag = ~np.eye(n, dtype=bool)
    wins = np.where(off_diag, g * np.clip(w, 0.0, 1.0) + 0.5 * prior_games, 0.0)
    total_games = wins + wins.T
    row_wins = np.sum(wins, axis=1)

    r = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        denom = np.sum(total_games / (r[:, None] + r[None, :]), axis=1)
        r_new = row_wins / np.maximum(denom, 1e-15)
        r_new = r_new / np.exp(np.mean(np.log(np.maximum(r_new, 1e-300))))
        max_log_diff = float(np.max(np.abs(np.log(np.maximum(r_new, 1e-300) / np.maximum(r, 1e-300)))))
        r = r_new
        if max_log_diff < tol:
            break

    return (anchor_elo + 400.0 * np.log10(r / r[anchor_idx])).astype(np.float64)


@dataclass(frozen=True)
class BehavioralMetrics:
    """Aggregated behavioral health metrics across evaluated matches."""

    ability_entropy_nats: float
    ability_entropy_norm: float
    dead_slot_rate: float
    per_verb_conditional_usage: dict[int, float]
    feint_bait_count: int
    feint_bait_rate: float
    feint_success_count: int
    feint_success_rate: float
    reaction_total: int
    reaction_self_combo_count: int
    reaction_counter_play_count: int
    reaction_self_combo_frac: float
    reaction_counter_play_frac: float
    median_time_to_first_damage_ticks: float
    shrine_contest_rate: float
    num_matches: int
    mean_match_duration_ticks: float = 0.0
    ko_rate: float = 0.0
    timeout_rate: float = 0.0

    hit_rate: float = 0.0
    median_aim_err_deg: float = 0.0
    sharp_flip_rate: float = 0.0
    airborne_pct: float = 0.0
    air_z_max: float = 0.0
    sharp_flip_rate_10hz: float = 0.0
    pillar_block_rate: float = 0.0
    steam_block_rate: float = 0.0
    storm_finish_rate: float = 0.0
    enemy_hit_reaction_count: int = 0
    self_combo_reaction_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit_rate": float(self.hit_rate),
            "median_aim_err_deg": float(self.median_aim_err_deg),
            "sharp_flip_rate": float(self.sharp_flip_rate),
            "airborne_pct": float(self.airborne_pct),
            "air_z_max": float(self.air_z_max),
            "sharp_flip_rate_10hz": float(self.sharp_flip_rate_10hz),
            "pillar_block_rate": float(self.pillar_block_rate),
            "steam_block_rate": float(self.steam_block_rate),
            "storm_finish_rate": float(self.storm_finish_rate),
            "enemy_hit_reaction_count": int(self.enemy_hit_reaction_count),
            "self_combo_reaction_count": int(self.self_combo_reaction_count),
            "ability_entropy_nats": float(self.ability_entropy_nats),
            "ability_entropy_norm": float(self.ability_entropy_norm),
            "dead_slot_rate": float(self.dead_slot_rate),
            "per_verb_conditional_usage": {
                int(k): float(v) for k, v in self.per_verb_conditional_usage.items()
            },
            "feint_bait_count": int(self.feint_bait_count),
            "feint_bait_rate": float(self.feint_bait_rate),
            "feint_success_count": int(self.feint_success_count),
            "feint_success_rate": float(self.feint_success_rate),
            "reaction_total": int(self.reaction_total),
            "reaction_self_combo_count": int(self.reaction_self_combo_count),
            "reaction_counter_play_count": int(self.reaction_counter_play_count),
            "reaction_self_combo_frac": float(self.reaction_self_combo_frac),
            "reaction_counter_play_frac": float(self.reaction_counter_play_frac),
            "median_time_to_first_damage_ticks": float(self.median_time_to_first_damage_ticks),
            "shrine_contest_rate": float(self.shrine_contest_rate),
            "num_matches": int(self.num_matches),
            "mean_match_duration_ticks": float(self.mean_match_duration_ticks),
            "ko_rate": float(self.ko_rate),
            "timeout_rate": float(self.timeout_rate),
        }


def _is_self_combo_reaction(
    src: int,
    dst: int,
    element_mask: np.ndarray,
    team_id: np.ndarray,
    reaction_id: int | None = None,
) -> bool:
    """Classify EVENT_REACTION as self-combo only if src possesses both required elements of reaction_id."""
    if not (0 <= src < MAX_FIGHTERS):
        return False
    if reaction_id is not None and reaction_id in _REACTION_ELEMENT_PAIRS:
        elem_a, elem_b = _REACTION_ELEMENT_PAIRS[reaction_id]
        return bool(element_mask[src, elem_a] and element_mask[src, elem_b])
    return int(np.sum(element_mask[src].astype(np.int32))) >= 2


def compute_behavioral_metrics_from_traces(
    *,
    valid_tick: np.ndarray,
    active_alive: np.ndarray,
    verb_mask: np.ndarray,
    actions_verb: np.ndarray,
    team_id: np.ndarray,
    element_mask: np.ndarray,
    event_valid: np.ndarray,
    event_type: np.ndarray,
    event_src: np.ndarray,
    event_dst: np.ndarray,
    event_reaction_id: np.ndarray | None = None,
    hp_dropped: np.ndarray | None = None,
    shrine_active: np.ndarray | None = None,
    shrine_progress: np.ndarray | None = None,
    shrine_contested: np.ndarray | None = None,
    any_fighter_dead: np.ndarray | None = None,
    max_ticks: int | None = None,
    fighter_mask: np.ndarray | None = None,
    event_ability_id: np.ndarray | None = None,
    actions_move: np.ndarray | None = None,
    cast_aim: np.ndarray | None = None,
    cast_range_tier: np.ndarray | None = None,
    ref_ang: np.ndarray | None = None,
    airborne: np.ndarray | None = None,
    nearest_enemy_los: np.ndarray | None = None,
    nearest_enemy_pillar_blocked: np.ndarray | None = None,
    nearest_enemy_steam_blocked: np.ndarray | None = None,
    storm_active: np.ndarray | None = None,
    pos_z: np.ndarray | None = None,
    action_repeat: int = 2,
) -> BehavioralMetrics:
    """Compute BehavioralMetrics deterministically from batched match trace arrays.

    Expected shapes (M = num_matches, T = ticks, E = MAX_EVENTS_PER_TICK):
        valid_tick: bool[M, T]
        active_alive: bool[M, T, 4]
        verb_mask: bool[M, T, 4, 16]
        actions_verb: int[M, T, 4]
        team_id: int[M, T, 4] or int[M, 4]
        element_mask: bool[M, 4, 4]
        event_valid: bool[M, T, E]
        event_type: uint8[M, T, E]
        event_src: int8[M, T, E]
        event_dst: int8[M, T, E]
        event_reaction_id: optional uint8[M, T, E]
        hp_dropped: optional bool[M, T]
        shrine_active: optional bool[M, T]
        shrine_progress: optional float32[M, T]
        shrine_contested: optional bool[M, T]
    """
    valid_tick_b = np.asarray(valid_tick, dtype=bool)
    m_count, t_count = valid_tick_b.shape
    t_cap = int(max_ticks) if max_ticks is not None else t_count

    active_alive_b = np.asarray(active_alive, dtype=bool)
    verb_mask_b = np.asarray(verb_mask, dtype=bool)
    actions_verb_i = np.asarray(actions_verb, dtype=np.int32)
    team_id_i = np.asarray(team_id, dtype=np.int32)
    if team_id_i.ndim == 2:
        team_id_i = np.broadcast_to(team_id_i[:, None, :], (m_count, t_count, MAX_FIGHTERS))
    element_mask_b = np.asarray(element_mask, dtype=bool)

    ev_valid = np.asarray(event_valid, dtype=bool) & valid_tick_b[:, :, None]
    ev_type = np.asarray(event_type, dtype=np.int32)
    ev_src = np.asarray(event_src, dtype=np.int32)
    ev_dst = np.asarray(event_dst, dtype=np.int32)
    ev_rx_id = np.asarray(event_reaction_id, dtype=np.int32) if event_reaction_id is not None else None

    # 1. Per-verb conditional usage, dead-slot rate, and ability entropy (verbs 1..15)
    all_slot_active = valid_tick_b[:, :, None] & active_alive_b  # (M, T, 4)
    slot_active = all_slot_active
    if fighter_mask is not None:
        fm_b = np.asarray(fighter_mask, dtype=bool)
        if fm_b.ndim == 2:
            fm_b = fm_b[:, None, :]
        slot_active = slot_active & fm_b
    avail_mask = slot_active[:, :, :, None] & verb_mask_b[:, :, :, 1:NUM_VERBS]  # (M, T, 4, 15)
    used_mask = avail_mask & (actions_verb_i[:, :, :, None] == np.arange(1, NUM_VERBS)[None, None, None, :])
    avail_counts = np.sum(avail_mask, axis=(0, 1, 2), dtype=np.int64)
    used_counts = np.sum(used_mask, axis=(0, 1, 2), dtype=np.int64)

    per_verb_usage: dict[int, float] = {}
    ever_avail_verbs: list[int] = []
    for idx in range(NUM_VERBS - 1):
        verb_id = idx + 1
        av = int(avail_counts[idx])
        us = int(used_counts[idx])
        if av > 0:
            ever_avail_verbs.append(verb_id)
            per_verb_usage[verb_id] = float(us / av)
        else:
            per_verb_usage[verb_id] = 0.0

    if ever_avail_verbs:
        dead_count = sum(1 for v in ever_avail_verbs if per_verb_usage[v] < _DEAD_SLOT_THRESHOLD)
        dead_slot_rate = float(dead_count / len(ever_avail_verbs))
    else:
        dead_slot_rate = 0.0

    total_used = int(np.sum(used_counts))
    if total_used > 0:
        probs = used_counts[used_counts > 0].astype(np.float64) / float(total_used)
        entropy_nats = float(-np.sum(probs * np.log(probs)))
    else:
        entropy_nats = 0.0

    if len(ever_avail_verbs) > 1:
        entropy_norm = float(np.clip(entropy_nats / math.log(len(ever_avail_verbs)), 0.0, 1.0))
    else:
        entropy_norm = 0.0

    scoped_events = ev_valid & (ev_src >= 0) & (ev_src < MAX_FIGHTERS)
    src_slot = np.clip(ev_src, 0, MAX_FIGHTERS - 1)
    if fighter_mask is not None:
        scoped_events &= np.take_along_axis(np.broadcast_to(fm_b, slot_active.shape), src_slot, axis=2)

    # 2. Feint-bait & 10-tick feint-success window
    feint_mask = scoped_events & (ev_type == EVENT_FEINT_CANCEL)
    feint_bait_count = int(np.sum(feint_mask))
    feint_bait_rate = float(feint_bait_count / max(m_count, 1))

    # Precompute per-(m, t, team) boolean: did `team` react defensively (dash/guard verb or event)?
    opp_verb_react = all_slot_active & (
        (actions_verb_i == VERB_DASH) | (actions_verb_i == VERB_GUARD_OR_CANCEL)
    )
    ev_react_mask = ev_valid & ((ev_type == EVENT_DASH) | (ev_type == EVENT_GUARD_BLOCK))

    feint_success_count = 0
    feint_indices = np.argwhere(feint_mask)
    for m_idx, t_idx, e_idx in feint_indices:
        src = int(ev_src[m_idx, t_idx, e_idx])
        if not (0 <= src < MAX_FIGHTERS):
            continue
        src_team = int(team_id_i[m_idx, t_idx, src])
        t_end = min(t_count, t_idx + 1 + _FEINT_SUCCESS_WINDOW_TICKS)
        if t_idx + 1 >= t_end:
            continue

        # Check opposing fighter verb usage in [t+1, t+10]
        is_opp_slot = team_id_i[m_idx, t_idx + 1 : t_end, :] != src_team
        if np.any(opp_verb_react[m_idx, t_idx + 1 : t_end, :] & is_opp_slot):
            feint_success_count += 1
            continue

        # Check opposing EVENT_DASH / EVENT_GUARD_BLOCK in [t+1, t+10]
        matched_ev = False
        for t2 in range(t_idx + 1, t_end):
            if not valid_tick_b[m_idx, t2]:
                continue
            for e2 in np.flatnonzero(ev_react_mask[m_idx, t2]):
                r_src = int(ev_src[m_idx, t2, e2])
                if 0 <= r_src < MAX_FIGHTERS and int(team_id_i[m_idx, t2, r_src]) != src_team:
                    matched_ev = True
                    break
            if matched_ev:
                break
        if matched_ev:
            feint_success_count += 1

    feint_success_rate = float(feint_success_count / max(feint_bait_count, 1))

    # 3. Reactions: self-combo vs counter-play
    rx_mask = ev_valid & (ev_type == EVENT_REACTION)
    rx_indices = np.argwhere(rx_mask)
    reaction_total = int(len(rx_indices))
    reaction_self_combo_count = 0
    for m_idx, t_idx, e_idx in rx_indices:
        src = int(ev_src[m_idx, t_idx, e_idx])
        dst = int(ev_dst[m_idx, t_idx, e_idx])
        rx_id = int(ev_rx_id[m_idx, t_idx, e_idx]) if ev_rx_id is not None else None
        if _is_self_combo_reaction(
            src,
            dst,
            element_mask_b[m_idx],
            team_id_i[m_idx, t_idx],
            reaction_id=rx_id,
        ):
            reaction_self_combo_count += 1
    reaction_counter_play_count = reaction_total - reaction_self_combo_count
    reaction_self_combo_frac = float(reaction_self_combo_count / max(reaction_total, 1))
    reaction_counter_play_frac = float(reaction_counter_play_count / max(reaction_total, 1))

    # 4. Median time to first damage (EVENT_HIT or active fighter HP drop)
    hit_tick_mask = np.any(ev_valid & (ev_type == EVENT_HIT), axis=-1)  # (M, T)
    if hp_dropped is not None:
        hp_dropped_b = np.asarray(hp_dropped, dtype=bool) & valid_tick_b
        hit_tick_mask = hit_tick_mask | hp_dropped_b
    first_hit_ticks = np.empty(m_count, dtype=np.float64)
    for m_idx in range(m_count):
        hits = np.flatnonzero(hit_tick_mask[m_idx])
        first_hit_ticks[m_idx] = float(hits[0]) if len(hits) > 0 else float(t_cap)
    median_ttfd = float(np.median(first_hit_ticks)) if m_count > 0 else float(t_cap)

    # 5. Shrine contest rate
    shrine_cap_match = np.any(ev_valid & (ev_type == EVENT_SHRINE_CAPTURE), axis=(1, 2))
    shrine_hit_match = shrine_cap_match.copy()
    if shrine_active is not None:
        sa = np.asarray(shrine_active, dtype=bool) & valid_tick_b
        if shrine_progress is not None:
            sp = np.asarray(shrine_progress, dtype=np.float32)
            shrine_hit_match |= np.any(sa & (sp > 0.0), axis=1)
        if shrine_contested is not None:
            sc = np.asarray(shrine_contested, dtype=bool)
            shrine_hit_match |= np.any(sa & sc, axis=1)
    elif shrine_contested is not None:
        sc = np.asarray(shrine_contested, dtype=bool) & valid_tick_b
        shrine_hit_match |= np.any(sc, axis=1)

    shrine_contest_rate = float(np.mean(shrine_hit_match)) if m_count > 0 else 0.0

    # 6. Match duration, KO rate, and timeout rate
    match_durations = np.sum(valid_tick_b, axis=1).astype(np.float64)
    ko_by_event = np.any(ev_valid & (ev_type == EVENT_KO), axis=(1, 2))
    if any_fighter_dead is not None:
        ko_by_dead = np.any(np.asarray(any_fighter_dead, dtype=bool) & valid_tick_b, axis=1)
        is_ko = ko_by_dead | ko_by_event
    else:
        is_ko = ko_by_event
    is_timeout = (~is_ko) & (match_durations >= float(t_cap))
    mean_match_duration_ticks = float(np.mean(match_durations)) if m_count > 0 else 0.0
    ko_rate = float(np.mean(is_ko)) if m_count > 0 else 0.0
    timeout_rate = float(np.mean(is_timeout)) if m_count > 0 else 0.0

    abilities = np.asarray(event_ability_id) if event_ability_id is not None else np.zeros_like(ev_type)
    offensive = (abilities != 0) & (abilities != VERB_DASH) & (abilities != VERB_GUARD_OR_CANCEL)
    releases = scoped_events & (ev_type == EVENT_CAST_RELEASE) & offensive
    release_count = int(releases.sum())
    hits = scoped_events & (ev_type == EVENT_HIT) & (ev_src != ev_dst) & (abilities != VERB_DASH)
    hit_rate = float(hits.sum() / release_count) if release_count else 0.0
    aimed_releases = releases & np.asarray(VERB_IS_AIMED)[abilities]
    if cast_range_tier is not None:
        self_targeted = np.take_along_axis(np.asarray(cast_range_tier), src_slot, axis=2) == 0
        aimed_releases &= ~(np.asarray(VERB_IS_GROUND_TARGETED)[abilities] & self_targeted)
    aim_errors = np.empty(0)
    if cast_aim is not None and ref_ang is not None:
        delta = np.asarray(cast_aim) - np.asarray(ref_ang)
        errors = np.abs((delta + np.pi) % (2 * np.pi) - np.pi) * (180.0 / np.pi)
        aim_errors = np.take_along_axis(errors, src_slot, axis=2)[aimed_releases]
    sharp_flip_rate = 0.0
    sharp_flip_rate_10hz = 0.0
    if actions_move is not None:
        moves = np.asarray(actions_move, dtype=np.int32)
        moving_pairs = slot_active[:, 1:] & slot_active[:, :-1] & (moves[:, 1:] > 0) & (moves[:, :-1] > 0)
        vecs = np.asarray(MOVE_VECS)[moves]
        sharp = np.sum(vecs[:, 1:] * vecs[:, :-1], axis=-1) < 0.7071
        sharp_flip_rate = float(np.sum(sharp & moving_pairs) / max(int(moving_pairs.sum()), 1))
        decision_moves = moves[:, ::action_repeat]
        decision_active = slot_active[:, ::action_repeat]
        pairs = decision_active[:, 1:] & decision_active[:, :-1] & (decision_moves[:, 1:] > 0) & (decision_moves[:, :-1] > 0)
        decision_vecs = np.asarray(MOVE_VECS)[decision_moves]
        flips = np.sum(decision_vecs[:, 1:] * decision_vecs[:, :-1], axis=-1) < 0.7071
        sharp_flip_rate_10hz = float(np.sum(flips & pairs) / max(int(pairs.sum()), 1))
    air_z_max = float(np.max(np.asarray(pos_z)[slot_active])) if pos_z is not None and np.any(slot_active) else 0.0
    airborne_pct = float(np.sum(np.asarray(airborne) & slot_active) / max(int(slot_active.sum()), 1)) if airborne is not None else 0.0
    blocked_count = 0
    if nearest_enemy_pillar_blocked is not None:
        blocked_count = int(np.sum(aimed_releases & np.take_along_axis(np.asarray(nearest_enemy_pillar_blocked), src_slot, axis=2)))
    elif nearest_enemy_los is not None:
        blocked_count = int(np.sum(aimed_releases & ~np.take_along_axis(np.asarray(nearest_enemy_los), src_slot, axis=2)))
    steam_blocked_count = 0
    if nearest_enemy_steam_blocked is not None:
        steam_blocked_count = int(np.sum(aimed_releases & np.take_along_axis(np.asarray(nearest_enemy_steam_blocked), src_slot, axis=2)))
    storm_finish_rate = 0.0
    if storm_active is not None and m_count > 0 and t_count > 0:
        last_valid = np.max(np.where(valid_tick_b, np.arange(t_count), -1), axis=1)
        terminal_storm = np.asarray(storm_active, dtype=bool)[np.arange(m_count), np.maximum(last_valid, 0)]
        storm_finish_rate = float(np.mean(terminal_storm & (last_valid >= 0)))
    scoped_self_combos = sum(
        _is_self_combo_reaction(
            int(ev_src[m, t, e]), int(ev_dst[m, t, e]), element_mask_b[m], team_id_i[m, t],
            reaction_id=int(ev_rx_id[m, t, e]) if ev_rx_id is not None else None,
        )
        for m, t, e in np.argwhere(scoped_events & (ev_type == EVENT_REACTION))
    )

    return BehavioralMetrics(
        hit_rate=hit_rate,
        median_aim_err_deg=float(np.median(aim_errors)) if aim_errors.size else 0.0,
        sharp_flip_rate=sharp_flip_rate,
        sharp_flip_rate_10hz=sharp_flip_rate_10hz,
        air_z_max=air_z_max,
        airborne_pct=airborne_pct,
        pillar_block_rate=float(blocked_count / max(int(aimed_releases.sum()), 1)),
        steam_block_rate=float(steam_blocked_count / max(int(aimed_releases.sum()), 1)),
        storm_finish_rate=storm_finish_rate,
        enemy_hit_reaction_count=int(np.sum(scoped_events & (ev_type == EVENT_REACTION) & (ev_dst >= 0))),
        self_combo_reaction_count=int(scoped_self_combos),
        ability_entropy_nats=entropy_nats,
        ability_entropy_norm=entropy_norm,
        dead_slot_rate=dead_slot_rate,
        per_verb_conditional_usage=per_verb_usage,
        feint_bait_count=feint_bait_count,
        feint_bait_rate=feint_bait_rate,
        feint_success_count=feint_success_count,
        feint_success_rate=feint_success_rate,
        reaction_total=reaction_total,
        reaction_self_combo_count=reaction_self_combo_count,
        reaction_counter_play_count=reaction_counter_play_count,
        reaction_self_combo_frac=reaction_self_combo_frac,
        reaction_counter_play_frac=reaction_counter_play_frac,
        median_time_to_first_damage_ticks=median_ttfd,
        shrine_contest_rate=shrine_contest_rate,
        num_matches=m_count,
        mean_match_duration_ticks=mean_match_duration_ticks,
        ko_rate=ko_rate,
        timeout_rate=timeout_rate,
    )


def _merge_behavioral_traces(traces: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([t[k] for t in traces], axis=0) for k in traces[0]}


def _build_tick_trace(
    st: EnvState,
    next_st: EnvState,
    amask: ActionMask,
    action: Action,
    info: Any,
    valid_tick: jnp.ndarray,
    shrine_xy: jnp.ndarray,
    env_config: EnvConfig,
) -> dict[str, jnp.ndarray]:
    hp_dropped = valid_tick & jnp.any(
        st.fighters.active & ((st.fighters.hp - next_st.fighters.hp) > 1e-5),
        axis=-1,
    )
    any_fighter_dead = valid_tick & jnp.any(
        next_st.fighters.active & ((~next_st.fighters.alive) | (next_st.fighters.hp <= 0.0)),
        axis=-1,
    )
    dist_shrine = safe_norm(st.fighters.pos[:, :, :2] - shrine_xy[None, None, :], axis=-1)
    on_shrine = st.fighters.active & st.fighters.alive & (dist_shrine <= SHRINE_RADIUS)
    t0_on = jnp.any(on_shrine & (st.fighters.team == 0), axis=-1)
    t1_on = jnp.any(on_shrine & (st.fighters.team == 1), axis=-1)
    f = st.fighters
    enemy = (f.team[..., :, None] != f.team[..., None, :]) & (f.active & f.alive)[..., None, :]
    d2 = jnp.sum((f.pos[..., None, :, :2] - f.pos[..., :, None, :2]) ** 2, axis=-1)
    nearest = jnp.argmin(jnp.where(enemy, d2, jnp.inf), axis=-1)
    has_enemy = jnp.any(enemy, axis=-1)
    nearest_los = jnp.take_along_axis(f.los_mask, nearest[..., None], axis=-1)[..., 0] & has_enemy
    _, pillar_blocked, steam_blocked = jax.vmap(compute_los_components)(f, st.pillars, st.zones)
    nearest_pillar_blocked = jnp.take_along_axis(pillar_blocked, nearest[..., None], axis=-1)[..., 0] & has_enemy
    nearest_steam_blocked = jnp.take_along_axis(steam_blocked, nearest[..., None], axis=-1)[..., 0] & has_enemy
    ground = jax.vmap(ground_height_at, in_axes=(0, None))(f.pos[..., :2], env_config.plinth_height)
    return {
        "valid_tick": valid_tick,
        "event_ability_id": info.events.ability_id,
        "actions_move": action.move,
        "cast_aim": next_st.fighters.cast_aim,
        "cast_range_tier": next_st.fighters.cast_range_tier,
        "ref_ang": jax.vmap(compute_reference_bearing)(f)[0],
        "airborne": f.pos[..., 2] > ground + 0.15,
        "pos_z": f.pos[..., 2],
        "nearest_enemy_los": nearest_los,
        "nearest_enemy_pillar_blocked": nearest_pillar_blocked,
        "nearest_enemy_steam_blocked": nearest_steam_blocked,
        "storm_active": next_st.objectives.storm_active,
        "active_alive": st.fighters.active & st.fighters.alive,
        "verb_mask": amask.verb,
        "actions_verb": action.verb,
        "event_valid": info.events.valid,
        "event_type": info.events.event_type,
        "event_src": info.events.src,
        "event_dst": info.events.dst,
        "event_reaction_id": info.events.reaction_id,
        "hp_dropped": hp_dropped,
        "any_fighter_dead": any_fighter_dead,
        "shrine_active": st.objectives.shrine_active,
        "shrine_progress": st.objectives.shrine_progress,
        "shrine_contested": t0_on & t1_on,
    }


@lru_cache(maxsize=32)
def _get_actor_vs_actor_jit(
    net_config: NetworkConfig,
    max_ticks: int,
    active_mask_tuple: tuple[bool, ...],
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
):
    """Build and cache a static-shape JIT runner for actor-vs-actor rollouts."""
    actor = EntityAttentionActor(config=net_config)
    active_mask = jnp.array(active_mask_tuple, dtype=jnp.bool_)
    shrine_xy = jnp.array(SHRINE_POS, dtype=jnp.float32)

    @jax.jit
    def _run_jit(
        p0: Any,
        p1: Any,
        env_config: EnvConfig,
        elem_masks: jnp.ndarray,
        rng_key: jnp.ndarray,
    ):
        batch_n = int(elem_masks.shape[0])
        k_reset, k_scan = jax.random.split(rng_key)
        reset_keys = jax.random.split(k_reset, batch_n)
        init_state = jax.vmap(reset, in_axes=(0, 0, None, None))(
            reset_keys, elem_masks, active_mask, env_config
        )
        c0 = init_actor_carry((batch_n, MAX_FIGHTERS), net_config)
        c1 = init_actor_carry((batch_n, MAX_FIGHTERS), net_config)
        zeros_done = jnp.zeros((batch_n, MAX_FIGHTERS), dtype=jnp.bool_)

        def _scan_step(carry, _):
            st, carry0, carry1, match_done, key = carry
            key, k0, k1 = jax.random.split(key, 3)

            obs = jax.vmap(build_actor_observation, in_axes=(0, None))(st, env_config)
            amask = jax.vmap(get_action_mask)(st)

            out0 = actor.apply(p0, obs, carry0, zeros_done)
            act0, _, _ = sample_action(
                k0, out0.logits, amask,
                actor=actor, params=p0, policy_h=out0.policy_h, temperature=eval_temperature,
            )

            out1 = actor.apply(p1, obs, carry1, zeros_done)
            act1, _, _ = sample_action(
                k1, out1.logits, amask,
                actor=actor, params=p1, policy_h=out1.policy_h, temperature=eval_temperature,
            )

            is_t0 = st.fighters.team == 0
            action = jax.tree.map(lambda a, b: jnp.where(is_t0, a, b), act0, act1)

            def _physics_tick(c, i):
                st_tick, done_tick = c
                tick_action = action._replace(
                    verb=jnp.where(i == 0, action.verb, jnp.zeros_like(action.verb)),
                    range_tier=jnp.where(i == 0, action.range_tier, jnp.zeros_like(action.range_tier)),
                )
                next_st, _, step_done, info = jax.vmap(lambda st, act, cfg: step(st, act, cfg, record_events=True), in_axes=(0, 0, None))(st_tick, tick_action, env_config)
                tick_mask = jax.vmap(get_action_mask)(st_tick)
                trace = _build_tick_trace(st_tick, next_st, tick_mask, tick_action, info, ~done_tick, shrine_xy, env_config)
                return (next_st, done_tick | step_done), trace

            (next_st, new_match_done), tick_trace = jax.lax.scan(
                _physics_tick, (st, match_done), jnp.arange(action_repeat)
            )
            return (next_st, out0.carry, out1.carry, new_match_done, key), tick_trace

        (final_st, _, _, _, _), traces = jax.lax.scan(
            _scan_step,
            (init_state, c0, c1, jnp.zeros((batch_n,), dtype=jnp.bool_), k_scan),
            None,
            length=max_ticks // action_repeat,
        )
        traces = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), traces)
        return final_st.winner_team, traces

    return _run_jit


def _run_batch_rollouts_actor_vs_actor(
    team0_actor_params: Any,
    team1_actor_params: Any,
    element_masks_batch: jnp.ndarray,
    *,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    max_ticks: int,
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
    seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run a static-shape JIT+vmap batch of 1v1 matches and return (winner_team[B], traces)."""
    batch_n = int(element_masks_batch.shape[0])
    run_jit = _get_actor_vs_actor_jit(net_config, max_ticks, _1V1_ACTIVE_MASK, action_repeat=action_repeat, eval_temperature=eval_temperature)
    winners, traces = run_jit(
        team0_actor_params,
        team1_actor_params,
        env_config,
        element_masks_batch,
        jax.random.PRNGKey(seed),
    )
    # Transpose (T, B, ...) -> (B, T, ...) for compute_behavioral_metrics_from_traces
    traces_np = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in traces.items()}
    traces_np["team_id"] = np.broadcast_to(
        np.array([0, 0, 1, 1], dtype=np.int32)[None, :], (batch_n, MAX_FIGHTERS)
    )
    traces_np["element_mask"] = np.asarray(element_masks_batch, dtype=bool)
    return np.asarray(winners, dtype=np.int32), traces_np


@lru_cache(maxsize=32)
def _get_actor_vs_policy_fn_jit(
    net_config: NetworkConfig,
    max_ticks: int,
    active_mask_tuple: tuple[bool, ...],
    policy_fn: OpponentPolicyFn,
    return_traces: bool = False,
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
):
    """Build and cache a static-shape JIT runner for actor-vs-policy_fn rollouts."""
    actor = EntityAttentionActor(config=net_config)
    active_mask = jnp.array(active_mask_tuple, dtype=jnp.bool_)
    shrine_xy = jnp.asarray(SHRINE_POS, dtype=jnp.float32)

    @jax.jit
    def _run_jit(
        p_actor: Any,
        actor_team_id: jnp.ndarray,
        env_config: EnvConfig,
        elem_masks: jnp.ndarray,
        rng_key: jnp.ndarray,
    ):
        batch_n = int(elem_masks.shape[0])
        k_reset, k_scan = jax.random.split(rng_key)
        reset_keys = jax.random.split(k_reset, batch_n)
        init_state = jax.vmap(reset, in_axes=(0, 0, None, None))(
            reset_keys, elem_masks, active_mask, env_config
        )
        c_actor = init_actor_carry((batch_n, MAX_FIGHTERS), net_config)
        zeros_done = jnp.zeros((batch_n, MAX_FIGHTERS), dtype=jnp.bool_)

        def _scan_step(carry, _):
            st, carry_a, match_done, key = carry
            key, k_act, k_opp = jax.random.split(key, 3)

            obs = jax.vmap(build_actor_observation, in_axes=(0, None))(st, env_config)
            amask = jax.vmap(get_action_mask)(st)

            out_a = actor.apply(p_actor, obs, carry_a, zeros_done)
            act_a, _, _ = sample_action(
                k_act, out_a.logits, amask,
                actor=actor, params=p_actor, policy_h=out_a.policy_h, temperature=eval_temperature,
            )

            opp_keys = jax.random.split(k_opp, batch_n)
            act_opp = jax.vmap(policy_fn)(st, amask, opp_keys)

            is_actor = st.fighters.team == actor_team_id
            action = jax.tree.map(lambda a, b: jnp.where(is_actor, a, b), act_a, act_opp)

            def _physics_tick(c, i):
                st_tick, done_tick = c
                tick_action = action._replace(
                    verb=jnp.where(i == 0, action.verb, jnp.zeros_like(action.verb)),
                    range_tier=jnp.where(i == 0, action.range_tier, jnp.zeros_like(action.range_tier)),
                )
                next_st, _, step_done, info = jax.vmap(lambda st, act, cfg: step(st, act, cfg, record_events=True), in_axes=(0, 0, None))(st_tick, tick_action, env_config)
                trace = (
                    _build_tick_trace(st_tick, next_st, jax.vmap(get_action_mask)(st_tick), tick_action, info, ~done_tick, shrine_xy, env_config)
                    if return_traces else None
                )
                return (next_st, done_tick | step_done), trace

            (next_st, new_match_done), tick_out = jax.lax.scan(
                _physics_tick, (st, match_done), jnp.arange(action_repeat)
            )
            return (next_st, out_a.carry, new_match_done, key), tick_out

        (final_st, _, _, _), traces = jax.lax.scan(
            _scan_step,
            (init_state, c_actor, jnp.zeros((batch_n,), dtype=jnp.bool_), k_scan),
            None,
            length=max_ticks // action_repeat,
        )
        if return_traces:
            traces = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), traces)
            return final_st.winner_team, traces
        return final_st.winner_team

    return _run_jit


def _run_batch_rollouts_actor_vs_policy_fn(
    actor_params: Any,
    policy_fn: OpponentPolicyFn,
    element_masks_batch: jnp.ndarray,
    *,
    actor_team: int,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    max_ticks: int,
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
    seed: int,
) -> np.ndarray:
    """Run a static-shape JIT+vmap batch of 1v1 matches vs a pure-JAX OpponentPolicyFn."""
    run_jit = _get_actor_vs_policy_fn_jit(net_config, max_ticks, _1V1_ACTIVE_MASK, policy_fn, action_repeat=action_repeat, eval_temperature=eval_temperature)
    winners = run_jit(
        actor_params,
        jnp.int32(actor_team),
        env_config,
        element_masks_batch,
        jax.random.PRNGKey(seed),
    )
    return np.asarray(winners, dtype=np.int32)


def evaluate_loadout_gate(
    actor_params: Any,
    env_cfg: EnvConfig,
    loadout_masks: tuple[int, ...],
    *,
    opponent_fn: OpponentPolicyFn = sparring_bot_action,
    matches_per_loadout: int = 16,
    max_ticks: int | None = None,
    temperature: float = 1.0,
    key: jax.Array | None = None,
    net_config: NetworkConfig = NetworkConfig(),
) -> dict[str, Any]:
    """Measure actor outcomes and behavior per loadout, balancing team assignments."""
    if not loadout_masks or any(m < 1 or m > 15 for m in loadout_masks):
        raise ValueError("loadout_masks must contain masks in 1..15")
    if matches_per_loadout < 1:
        raise ValueError("matches_per_loadout must be >= 1")
    configure_jax_fp32()
    max_ticks = int(env_cfg.max_ticks) if max_ticks is None else max_ticks
    key = jax.random.PRNGKey(0) if key is None else key
    run = _get_actor_vs_policy_fn_jit(
        net_config, max_ticks, _1V1_ACTIVE_MASK, opponent_fn,
        return_traces=True, action_repeat=2, eval_temperature=temperature,
    )
    all_traces: list[dict[str, np.ndarray]] = []
    all_outcomes: list[np.ndarray] = []
    per_loadout: dict[str, Any] = {}

    def summarize(outcomes: np.ndarray, traces: list[dict[str, np.ndarray]]) -> dict[str, Any]:
        return {
            "win_rate": float(np.mean(outcomes == 1)),
            "draw_rate": float(np.mean(outcomes == 0)),
            "loss_rate": float(np.mean(outcomes == -1)),
            "matches": int(outcomes.size),
            "behavioral": compute_behavioral_metrics_from_traces(
                **_merge_behavioral_traces(traces), max_ticks=max_ticks,
            ).to_dict(),
        }

    for mask in loadout_masks:
        traces = []
        outcomes = []
        for team, count in ((0, (matches_per_loadout + 1) // 2), (1, matches_per_loadout // 2)):
            if count == 0:
                continue
            opponent_masks = [loadout_masks[i % len(loadout_masks)] for i in range(count)]
            elements = jnp.stack([
                make_element_masks_1v1(mask, opp) if team == 0 else make_element_masks_1v1(opp, mask)
                for opp in opponent_masks
            ])
            key, run_key = jax.random.split(key)
            winners, trace = run(_extract_actor_params(actor_params), jnp.int32(team), env_cfg, elements, run_key)
            tr = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in trace.items()}
            tr["team_id"] = np.broadcast_to(np.array([0, 0, 1, 1]), (count, MAX_FIGHTERS))
            tr["element_mask"] = np.asarray(elements)
            tr["fighter_mask"] = np.broadcast_to(np.arange(MAX_FIGHTERS) == team * 2, (count, MAX_FIGHTERS))
            traces.append(tr)
            winners = np.asarray(winners)
            outcomes.append(np.where(winners == team, 1, np.where(winners < 0, 0, -1)))
        combined = np.concatenate(outcomes)
        per_loadout[str(mask)] = summarize(combined, traces)
        all_outcomes.append(combined)
        all_traces.extend(traces)
    return {"overall": summarize(np.concatenate(all_outcomes), all_traces), "per_loadout": per_loadout}


def evaluate_specialist_vs_dummy(
    actor_params: Any,
    policy_fn: OpponentPolicyFn,
    *,
    specialist_mask: int,
    net_config: NetworkConfig = NetworkConfig(),
    env_config: EnvConfig | None = None,
    matches_per_opponent: int = 16,
    max_ticks: int = MAX_TICKS,
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a specialist against a policy_fn across {1, 2, 4, 8} and compute behavioral metrics."""
    configure_jax_fp32()
    if env_config is None:
        env_config = default_config()
    if not (1 <= specialist_mask <= 15):
        raise ValueError(f"specialist_mask must be in 1..15, got {specialist_mask}")
    if matches_per_opponent < 1:
        raise ValueError(f"matches_per_opponent must be >= 1, got {matches_per_opponent}")

    p_actor = _extract_actor_params(actor_params)
    run_jit = _get_actor_vs_policy_fn_jit(
        net_config, max_ticks, _1V1_ACTIVE_MASK, policy_fn, return_traces=True, action_repeat=action_repeat, eval_temperature=eval_temperature
    )

    opp_masks = (1, 2, 4, 8)
    n_t0 = (matches_per_opponent + 1) // 2
    n_t1 = matches_per_opponent - n_t0

    per_opp_wr: dict[str, float] = {}
    all_traces: list[dict[str, np.ndarray]] = []
    total_wins = 0.0
    total_games = 0

    for idx, opp_mask in enumerate(opp_masks):
        opp_scores: list[float] = []
        if n_t0 > 0:
            em0 = jnp.broadcast_to(
                make_element_masks_1v1(specialist_mask, opp_mask)[None, :, :],
                (n_t0, MAX_FIGHTERS, 4),
            )
            w0, tr0 = run_jit(
                p_actor, jnp.int32(0), env_config, em0, jax.random.PRNGKey(seed + idx * 101 + 1)
            )
            tr0_np = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in tr0.items()}
            tr0_np["team_id"] = np.broadcast_to(
                np.array([0, 0, 1, 1], dtype=np.int32)[None, :], (n_t0, MAX_FIGHTERS)
            )
            tr0_np["element_mask"] = np.asarray(em0, dtype=bool)
            tr0_np["fighter_mask"] = np.broadcast_to(
                np.array([True, False, False, False], dtype=bool)[None, :], (n_t0, MAX_FIGHTERS)
            )
            all_traces.append(tr0_np)
            for wt in np.asarray(w0, dtype=np.int32):
                opp_scores.append(1.0 if int(wt) == 0 else (0.0 if int(wt) == 1 else 0.5))

        if n_t1 > 0:
            em1 = jnp.broadcast_to(
                make_element_masks_1v1(opp_mask, specialist_mask)[None, :, :],
                (n_t1, MAX_FIGHTERS, 4),
            )
            w1, tr1 = run_jit(
                p_actor, jnp.int32(1), env_config, em1, jax.random.PRNGKey(seed + idx * 101 + 2)
            )
            tr1_np = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in tr1.items()}
            tr1_np["team_id"] = np.broadcast_to(
                np.array([0, 0, 1, 1], dtype=np.int32)[None, :], (n_t1, MAX_FIGHTERS)
            )
            tr1_np["element_mask"] = np.asarray(em1, dtype=bool)
            tr1_np["fighter_mask"] = np.broadcast_to(
                np.array([False, False, True, False], dtype=bool)[None, :], (n_t1, MAX_FIGHTERS)
            )
            all_traces.append(tr1_np)
            for wt in np.asarray(w1, dtype=np.int32):
                opp_scores.append(1.0 if int(wt) == 1 else (0.0 if int(wt) == 0 else 0.5))

        w_sum = float(sum(opp_scores))
        per_opp_wr[loadout_name(opp_mask)] = w_sum / float(matches_per_opponent)
        total_wins += w_sum
        total_games += matches_per_opponent

    merged = _merge_behavioral_traces(all_traces)
    behavioral = compute_behavioral_metrics_from_traces(**merged, max_ticks=max_ticks)
    return {
        "specialist_mask": int(specialist_mask),
        "specialist_name": loadout_name(specialist_mask),
        "total_matches": total_games,
        "win_rate": total_wins / float(max(total_games, 1)),
        "per_opponent_win_rate": per_opp_wr,
        "per_verb_conditional_usage": {
            int(k): float(v) for k, v in behavioral.per_verb_conditional_usage.items()
        },
        "behavioral": behavioral.to_dict(),
    }


@dataclass(frozen=True)
class Eval15x15Result:
    """Complete 15x15 round-robin evaluation, Nash equilibrium, Elo, and behavioral audit."""

    win_matrix: np.ndarray
    nash_weights: np.ndarray
    nash_support_size: int
    nash_value: float
    nash_exploitability: float
    elo_ratings: np.ndarray
    loadout_names: tuple[str, ...]
    behavioral: BehavioralMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "win_matrix": self.win_matrix.astype(float).tolist(),
            "nash_weights": self.nash_weights.astype(float).tolist(),
            "nash_support_size": int(self.nash_support_size),
            "nash_value": float(self.nash_value),
            "nash_exploitability": float(self.nash_exploitability),
            "elo_ratings": self.elo_ratings.astype(float).tolist(),
            "loadout_names": list(self.loadout_names),
            "behavioral": self.behavioral.to_dict(),
        }


def evaluate_15x15_round_robin(
    actor_params: Any,
    *,
    net_config: NetworkConfig = NetworkConfig(),
    env_config: EnvConfig | None = None,
    matches_per_pair: int = 2,
    max_ticks: int = MAX_TICKS,
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
    seed: int = 0,
    batch_size: int = 225,
) -> Eval15x15Result:
    """Evaluate a policy across all 225 ordered 1v1 loadout pairs (1..15 x 1..15)."""
    configure_jax_fp32()
    if env_config is None:
        env_config = default_config()
    if matches_per_pair < 1:
        raise ValueError(f"matches_per_pair must be >= 1, got {matches_per_pair}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    p_actor = _extract_actor_params(actor_params)

    # Precompute all 15x15 ordered pairs repeated matches_per_pair times
    pairs: list[tuple[int, int]] = []
    elem_list: list[jnp.ndarray] = []
    for _rep in range(matches_per_pair):
        for i in range(15):
            for j in range(15):
                pairs.append((i, j))
                elem_list.append(make_element_masks_1v1(i + 1, j + 1))

    total_matches = len(pairs)
    all_elem_masks = jnp.stack(elem_list, axis=0)  # (total_matches, 4, 4)

    all_winners: list[np.ndarray] = []
    all_traces: list[dict[str, np.ndarray]] = []

    for start in range(0, total_matches, batch_size):
        end = min(start + batch_size, total_matches)
        chunk = all_elem_masks[start:end]
        actual_n = int(chunk.shape[0])
        if actual_n < batch_size:
            pad_n = batch_size - actual_n
            pad = jnp.repeat(chunk[:1], pad_n, axis=0)
            chunk_padded = jnp.concatenate([chunk, pad], axis=0)
        else:
            chunk_padded = chunk

        w_batch, tr_batch = _run_batch_rollouts_actor_vs_actor(
            p_actor,
            p_actor,
            chunk_padded,
            net_config=net_config,
            env_config=env_config,
            max_ticks=max_ticks,
            action_repeat=action_repeat,
            eval_temperature=eval_temperature,
            seed=seed + start,
        )
        all_winners.append(w_batch[:actual_n])
        all_traces.append({k: v[:actual_n] for k, v in tr_batch.items()})

    winners_flat = np.concatenate(all_winners, axis=0)
    merged_traces = _merge_behavioral_traces(all_traces)

    raw_wins = np.zeros((15, 15), dtype=np.float64)
    raw_games = np.zeros((15, 15), dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        wt = int(winners_flat[idx])
        score = 1.0 if wt == 0 else (0.0 if wt == 1 else 0.5)
        raw_wins[i, j] += score
        raw_games[i, j] += 1.0

    raw_rate = raw_wins / np.maximum(raw_games, 1.0)
    win_matrix = 0.5 * (raw_rate + (1.0 - raw_rate.T))
    np.fill_diagonal(win_matrix, 0.5)

    sym_games = raw_games + raw_games.T
    np.fill_diagonal(sym_games, 0.0)

    nash_w, nash_val, nash_exp = solve_nash_zero_sum(win_matrix)
    support_size = int(np.sum(nash_w > 1e-3))
    elo_ratings = compute_bradley_terry_elo(win_matrix, games_matrix=sym_games)
    behavioral = compute_behavioral_metrics_from_traces(**merged_traces, max_ticks=max_ticks)

    return Eval15x15Result(
        win_matrix=win_matrix,
        nash_weights=nash_w,
        nash_support_size=support_size,
        nash_value=nash_val,
        nash_exploitability=nash_exp,
        elo_ratings=elo_ratings,
        loadout_names=tuple(loadout_name(k) for k in range(1, 16)),
        behavioral=behavioral,
    )


def _estimate_elo_against_fixed_anchors(
    wins_vs_anchor: np.ndarray,
    games_vs_anchor: np.ndarray,
    anchor_elos: np.ndarray,
    *,
    prior_games: float = 1e-2,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> float:
    """Estimate candidate Elo by solving the penalized Bradley-Terry score equation via Brent's method."""
    if len(anchor_elos) == 0:
        return 1500.0
    elos_arr = np.asarray(anchor_elos, dtype=np.float64)
    w_eff = np.asarray(wins_vs_anchor, dtype=np.float64) + 0.5 * prior_games
    n_eff = np.asarray(games_vs_anchor, dtype=np.float64) + prior_games
    elo_scale = math.log(10.0) / 400.0

    def _score_eq(elo: float) -> float:
        z = np.clip(elo_scale * (elo - elos_arr), -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(np.sum(w_eff - n_eff * p))

    lo = float(np.min(elos_arr)) - 2500.0
    hi = float(np.max(elos_arr)) + 2500.0
    while _score_eq(lo) < 0.0:
        lo -= 2500.0
    while _score_eq(hi) > 0.0:
        hi += 2500.0

    return float(scipy.optimize.brentq(_score_eq, lo, hi, xtol=tol, maxiter=max(max_iter, 100)))


def evaluate_vs_anchors(
    actor_params: Any,
    anchors: dict[str, Any],
    *,
    net_config: NetworkConfig = NetworkConfig(),
    env_config: EnvConfig | None = None,
    matches_per_anchor: int = 8,
    max_ticks: int = MAX_TICKS,
    action_repeat: int = 2,
    eval_temperature: float = 1.0,
    seed: int = 0,
    anchor_elos: dict[str, float] | None = None,
    anchor_masks: dict[str, int] | None = None,
    loadout_masks: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate actor_params against named anchors (actor PyTrees or OpponentPolicyFn callables)."""
    configure_jax_fp32()
    if env_config is None:
        env_config = default_config()
    if matches_per_anchor < 1:
        raise ValueError(f"matches_per_anchor must be >= 1, got {matches_per_anchor}")

    p_actor = _extract_actor_params(actor_params)
    anchor_elo_map = anchor_elos or {}
    for name in anchors:
        if name in anchor_elo_map and not math.isfinite(float(anchor_elo_map[name])):
            raise ValueError(f"Anchor Elo for {name!r} must be finite")
    anchor_mask_map = anchor_masks or {}

    per_anchor_wr: dict[str, float] = {}
    per_anchor_games: dict[str, int] = {}
    resolved_anchor_elos: dict[str, float] = {}

    wins_arr: list[float] = []
    games_arr: list[float] = []
    elos_arr: list[float] = []

    n_t0 = (matches_per_anchor + 1) // 2
    n_t1 = matches_per_anchor - n_t0

    for idx, (name, anchor) in enumerate(anchors.items()):
        a_seed = seed + idx * 1009
        elem_key = jax.random.PRNGKey(a_seed)
        elem_masks = sample_element_masks(elem_key, matches_per_anchor)
        if loadout_masks is not None:
            if not loadout_masks or any(m < 1 or m > 15 for m in loadout_masks):
                raise ValueError("loadout_masks must contain masks in 1..15")
            choices = jax.random.choice(elem_key, jnp.asarray(loadout_masks), (matches_per_anchor, MAX_FIGHTERS))
            elem_masks = (choices[..., None] & (1 << jnp.arange(4))) != 0
        is_fn = callable(anchor)

        scores: list[float] = []
        fixed_mask = anchor_mask_map.get(name)
        fixed_vec = (
            jnp.array([(int(fixed_mask) >> b) & 1 for b in range(4)], dtype=jnp.bool_)
            if fixed_mask is not None
            else None
        )
        if n_t0 > 0:
            em0 = elem_masks[:n_t0]
            if fixed_vec is not None:
                em0 = em0.at[:, 2, :].set(fixed_vec)
            if is_fn:
                w0 = _run_batch_rollouts_actor_vs_policy_fn(
                    p_actor,
                    anchor,
                    em0,
                    actor_team=0,
                    net_config=net_config,
                    env_config=env_config,
                    max_ticks=max_ticks,
                    action_repeat=action_repeat,
                    eval_temperature=eval_temperature,
                    seed=a_seed + 1,
                )
            else:
                w0, _ = _run_batch_rollouts_actor_vs_actor(
                    p_actor,
                    _extract_actor_params(anchor),
                    em0,
                    net_config=net_config,
                    env_config=env_config,
                    max_ticks=max_ticks,
                    action_repeat=action_repeat,
                    eval_temperature=eval_temperature,
                    seed=a_seed + 1,
                )
            for wt in w0:
                scores.append(1.0 if int(wt) == 0 else (0.0 if int(wt) == 1 else 0.5))

        if n_t1 > 0:
            em1 = elem_masks[n_t0:]
            if fixed_vec is not None:
                em1 = em1.at[:, 0, :].set(fixed_vec)
            if is_fn:
                w1 = _run_batch_rollouts_actor_vs_policy_fn(
                    p_actor,
                    anchor,
                    em1,
                    actor_team=1,
                    net_config=net_config,
                    env_config=env_config,
                    max_ticks=max_ticks,
                    action_repeat=action_repeat,
                    eval_temperature=eval_temperature,
                    seed=a_seed + 2,
                )
            else:
                w1, _ = _run_batch_rollouts_actor_vs_actor(
                    _extract_actor_params(anchor),
                    p_actor,
                    em1,
                    net_config=net_config,
                    env_config=env_config,
                    max_ticks=max_ticks,
                    action_repeat=action_repeat,
                    eval_temperature=eval_temperature,
                    seed=a_seed + 2,
                )
            for wt in w1:
                scores.append(1.0 if int(wt) == 1 else (0.0 if int(wt) == 0 else 0.5))

        win_sum = float(sum(scores))
        wr = win_sum / float(matches_per_anchor)
        a_elo = float(anchor_elo_map.get(name, 1500.0))

        per_anchor_wr[name] = wr
        per_anchor_games[name] = matches_per_anchor
        resolved_anchor_elos[name] = a_elo
        wins_arr.append(win_sum)
        games_arr.append(float(matches_per_anchor))
        elos_arr.append(a_elo)

    total_games = int(sum(per_anchor_games.values()))
    overall_wr = float(sum(wins_arr) / total_games) if total_games > 0 else 0.5
    est_elo = _estimate_elo_against_fixed_anchors(
        np.asarray(wins_arr, dtype=np.float64),
        np.asarray(games_arr, dtype=np.float64),
        np.asarray(elos_arr, dtype=np.float64),
    )

    return {
        "per_anchor_win_rate": per_anchor_wr,
        "per_anchor_games": per_anchor_games,
        "overall_win_rate": overall_wr,
        "estimated_elo": est_elo,
        "anchor_elos": resolved_anchor_elos,
        "total_matches": total_games,
    }


@dataclass(frozen=True)
class CuratedReplay:
    """Ranked highlight replay produced by the automated drama curator."""

    replay: KxrReplay
    drama_score: float
    drama_metrics: dict[str, Any]
    match_label: str
    output_path: Path | None


def _sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_")
    return cleaned or "match"


def curate_top_drama_replays(
    team0_params: RLParams,
    opponent_specs: list[dict[str, Any]],
    *,
    top_k: int = 3,
    net_config: NetworkConfig = NetworkConfig(),
    env_config: EnvConfig | None = None,
    max_ticks: int = MAX_TICKS,
    action_repeat: int = 2,
    seed: int = 0,
    output_dir: str | Path | None = None,
) -> list[CuratedReplay]:
    """Run candidate matches via rollout_to_kxr, rank by composite_drama_score, and optionally save top_k."""
    configure_jax_fp32()
    if env_config is None:
        env_config = default_config()
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not opponent_specs:
        return []

    candidates: list[tuple[float, int, KxrReplay, dict[str, Any], str]] = []
    for idx, spec in enumerate(opponent_specs):
        label = str(spec.get("label", f"match_{idx}"))
        opp_actor = spec.get("actor_params")
        if opp_actor is not None:
            opp_actor = _extract_actor_params(opp_actor)
        opp_fn: Callable | None = spec.get("policy_fn")

        elem_masks = spec.get("element_masks")
        if elem_masks is not None:
            elem_masks = jnp.asarray(elem_masks, dtype=jnp.bool_)
        active_mask = spec.get("active_mask")
        if active_mask is not None:
            active_mask = jnp.asarray(active_mask, dtype=jnp.bool_)

        policy_ids = tuple(spec.get("policy_ids", ("rl_team0", "rl_team0", label, label)))
        policy_elos = tuple(float(x) for x in spec.get("policy_elos", (1500.0, 1500.0, 1500.0, 1500.0)))
        match_seed = int(spec.get("seed", seed + idx))

        replay = rollout_to_kxr(
            team0_params,
            opp_actor,
            net_config=net_config,
            env_config=env_config,
            element_masks=elem_masks,
            active_mask=active_mask,
            seed=match_seed,
            max_ticks=max_ticks,
            action_repeat=action_repeat,
            policy_ids=policy_ids,  # type: ignore[arg-type]
            policy_elos=policy_elos,  # type: ignore[arg-type]
            output_path=None,
            team1_policy_fn=opp_fn,
        )
        drama_metrics = dict(replay.header.get("drama_metrics", {}))
        drama_score = float(drama_metrics.get("composite_drama_score", 0.0))
        candidates.append((drama_score, idx, replay, drama_metrics, label))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected = candidates[:top_k]

    out_dir_path: Path | None = None
    if output_dir is not None:
        out_dir_path = Path(output_dir)
        out_dir_path.mkdir(parents=True, exist_ok=True)

    results: list[CuratedReplay] = []
    for rank, (score, _idx, replay, drama_metrics, label) in enumerate(selected):
        out_path: Path | None = None
        if out_dir_path is not None:
            out_path = out_dir_path / f"top_{rank + 1}_{_sanitize_label(label)}.kxr"
            save_kxr(replay, out_path)
        results.append(
            CuratedReplay(
                replay=replay,
                drama_score=score,
                drama_metrics=drama_metrics,
                match_label=label,
                output_path=out_path,
            )
        )
    return results
