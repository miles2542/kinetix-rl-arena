"""Tests for Nash/Elo solvers, behavioral health metrics, 15x15 evaluator, and drama curator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import numpy as np
import pytest

from kinetix.replay.codec import load_kxr
from kinetix.rl.eval import (
    BehavioralMetrics,
    CuratedReplay,
    Eval15x15Result,
    _estimate_elo_against_fixed_anchors,
    compute_behavioral_metrics_from_traces,
    compute_bradley_terry_elo,
    curate_top_drama_replays,
    evaluate_15x15_round_robin,
    evaluate_specialist_vs_dummy,
    evaluate_vs_anchors,
    solve_nash_zero_sum,
)
from kinetix.rl.networks import NetworkConfig, init_rl_params
from kinetix.rl.rollout import dummy_bot_action
from kinetix.sim.config import (
    EVENT_FEINT_CANCEL,
    EVENT_GUARD_BLOCK,
    EVENT_HIT,
    EVENT_KO,
    EVENT_REACTION,
    EVENT_SHRINE_CAPTURE,
    MAX_EVENTS_PER_TICK,
    MAX_FIGHTERS,
    NUM_VERBS,
    REACTION_FIRESTORM,
    VERB_DASH,
    VERB_FIRE_1,
    VERB_GUARD_OR_CANCEL,
    VERB_IDLE,
    VERB_PRIMARY,
)


def test_eval_macro_steps_keep_two_physics_traces():
    import jax.numpy as jnp
    from kinetix.rl.eval import _run_batch_rollouts_actor_vs_actor
    from kinetix.sim.config import default_config
    from kinetix.sim.env import make_element_masks_1v1

    cfg = NetworkConfig(d_model=24, num_heads=2, num_attn_layers=1, gru_hidden=32)
    params = init_rl_params(jax.random.PRNGKey(950), cfg)
    _, traces = _run_batch_rollouts_actor_vs_actor(params.actor, params.actor, make_element_masks_1v1(1, 2)[None, ...], net_config=cfg, env_config=default_config()._replace(max_ticks=jnp.int32(3)), max_ticks=4, seed=951, action_repeat=2)
    np.testing.assert_array_equal(traces["valid_tick"], [[True, True, True, False]])
    assert traces["actions_verb"].shape == (1, 4, 4)
    np.testing.assert_array_equal(traces["actions_verb"][:, 1::2], np.zeros((1, 2, 4), dtype=np.int32))


def test_solve_nash_rock_paper_scissors():
    rps = np.array(
        [
            [0.5, 0.0, 1.0],
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    weights, val, exp = solve_nash_zero_sum(rps)
    np.testing.assert_allclose(weights, np.full(3, 1.0 / 3.0), atol=1e-7)
    assert math.isclose(val, 0.5, abs_tol=1e-7)
    assert exp < 1e-8


def test_solve_nash_strictly_dominated_4x4():
    w = np.array(
        [
            [0.5, 1.0, 1.0, 1.0],
            [0.0, 0.5, 0.8, 0.2],
            [0.0, 0.2, 0.5, 0.7],
            [0.0, 0.8, 0.3, 0.5],
        ],
        dtype=np.float64,
    )
    weights, val, exp = solve_nash_zero_sum(w)
    np.testing.assert_allclose(weights, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-8)
    assert math.isclose(val, 0.5, abs_tol=1e-8)
    assert exp < 1e-8


def test_solve_nash_synthetic_15x15():
    rng = np.random.default_rng(123)
    raw = rng.uniform(0.0, 1.0, size=(15, 15))
    w = 0.5 * (raw + (1.0 - raw.T))
    np.fill_diagonal(w, 0.5)

    weights, val, exp = solve_nash_zero_sum(w)
    assert weights.shape == (15,)
    assert np.all(weights >= 0.0)
    assert math.isclose(float(np.sum(weights)), 1.0, abs_tol=1e-9)
    assert math.isclose(val, 0.5, abs_tol=1e-6)
    assert exp < 1e-7


def test_compute_bradley_terry_elo_ordering_and_extremes():
    # Transitive 4-player matrix A > B > C > D, with extreme 100%/0% entries
    w = np.array(
        [
            [0.5, 1.0, 1.0, 1.0],
            [0.0, 0.5, 0.8, 1.0],
            [0.0, 0.2, 0.5, 1.0],
            [0.0, 0.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    elos = compute_bradley_terry_elo(w, anchor_idx=1, anchor_elo=1500.0)
    assert elos.shape == (4,)
    assert np.all(np.isfinite(elos))
    assert math.isclose(float(elos[1]), 1500.0, abs_tol=1e-9)
    assert elos[0] > elos[1] > elos[2] > elos[3]


def _make_empty_traces(num_matches: int, num_ticks: int) -> dict[str, np.ndarray]:
    return {
        "valid_tick": np.ones((num_matches, num_ticks), dtype=bool),
        "active_alive": np.broadcast_to(
            np.array([True, False, True, False], dtype=bool)[None, None, :],
            (num_matches, num_ticks, MAX_FIGHTERS),
        ).copy(),
        "verb_mask": np.zeros((num_matches, num_ticks, MAX_FIGHTERS, NUM_VERBS), dtype=bool),
        "actions_verb": np.zeros((num_matches, num_ticks, MAX_FIGHTERS), dtype=np.int32),
        "team_id": np.broadcast_to(
            np.array([0, 0, 1, 1], dtype=np.int32)[None, :], (num_matches, MAX_FIGHTERS)
        ).copy(),
        "element_mask": np.zeros((num_matches, MAX_FIGHTERS, 4), dtype=bool),
        "event_valid": np.zeros((num_matches, num_ticks, MAX_EVENTS_PER_TICK), dtype=bool),
        "event_type": np.zeros((num_matches, num_ticks, MAX_EVENTS_PER_TICK), dtype=np.uint8),
        "event_src": np.full((num_matches, num_ticks, MAX_EVENTS_PER_TICK), -1, dtype=np.int8),
        "event_dst": np.full((num_matches, num_ticks, MAX_EVENTS_PER_TICK), -1, dtype=np.int8),
        "shrine_active": np.zeros((num_matches, num_ticks), dtype=bool),
        "shrine_progress": np.zeros((num_matches, num_ticks), dtype=np.float32),
        "shrine_contested": np.zeros((num_matches, num_ticks), dtype=bool),
    }


def test_behavioral_metrics_synthetic_traces():
    # 3 matches, 100 ticks each
    m_count, t_count = 3, 100
    tr = _make_empty_traces(m_count, t_count)
    # Mark ticks 50..99 invalid in match 2 to verify post-done ticks are excluded
    tr["valid_tick"][2, 50:] = False

    # Element masks: slot 0 in match 0 has 2 elements (Fire+Water), slot 2 has 1 element (Fire)
    tr["element_mask"][0, 0] = [True, True, False, False]
    tr["element_mask"][0, 2] = [True, False, False, False]
    tr["element_mask"][1, 0] = [True, False, False, False]
    tr["element_mask"][1, 2] = [False, True, False, False]

    # Verbs available on slot 0 in match 0 for all 100 ticks:
    # VERB_PRIMARY (1): used 50/100 = 0.50 (alive)
    # VERB_DASH (2): used 2/100 = 0.02 (NOT dead, threshold is < 0.02)
    # VERB_FIRE_1 (4): used 1/100 = 0.01 (DEAD, < 0.02)
    tr["verb_mask"][0, :, 0, VERB_PRIMARY] = True
    tr["verb_mask"][0, :, 0, VERB_DASH] = True
    tr["verb_mask"][0, :, 0, VERB_FIRE_1] = True

    tr["actions_verb"][0, :50, 0] = VERB_PRIMARY
    tr["actions_verb"][0, 50:52, 0] = VERB_DASH
    tr["actions_verb"][0, 52, 0] = VERB_FIRE_1
    tr["actions_verb"][0, 53:, 0] = VERB_IDLE

    # Feints in match 0 (slot 0, team 0):
    # Feint 1 at tick 10 -> opponent (slot 2, team 1) uses VERB_DASH at tick 20 (exact +10 tick boundary: HIT!)
    tr["event_valid"][0, 10, 0] = True
    tr["event_type"][0, 10, 0] = EVENT_FEINT_CANCEL
    tr["event_src"][0, 10, 0] = 0
    tr["actions_verb"][0, 20, 2] = VERB_DASH

    # Feint 2 at tick 30 -> opponent emits EVENT_GUARD_BLOCK at tick 35 (+5 ticks: HIT!)
    tr["event_valid"][0, 30, 0] = True
    tr["event_type"][0, 30, 0] = EVENT_FEINT_CANCEL
    tr["event_src"][0, 30, 0] = 0
    tr["event_valid"][0, 35, 0] = True
    tr["event_type"][0, 35, 0] = EVENT_GUARD_BLOCK
    tr["event_src"][0, 35, 0] = 2

    # Feint 3 at tick 60 -> opponent uses VERB_GUARD_OR_CANCEL at tick 71 (+11 ticks: MISS!)
    tr["event_valid"][0, 60, 0] = True
    tr["event_type"][0, 60, 0] = EVENT_FEINT_CANCEL
    tr["event_src"][0, 60, 0] = 0
    tr["actions_verb"][0, 71, 2] = VERB_GUARD_OR_CANCEL

    # Reactions:
    # 1) match 0 tick 40: src=0 (2 elements), dst=2 -> self_combo
    tr["event_valid"][0, 40, 0] = True
    tr["event_type"][0, 40, 0] = EVENT_REACTION
    tr["event_src"][0, 40, 0] = 0
    tr["event_dst"][0, 40, 0] = 2
    # 2) match 0 tick 45: src=2 (1 element), dst=0 -> counter_play
    tr["event_valid"][0, 45, 0] = True
    tr["event_type"][0, 45, 0] = EVENT_REACTION
    tr["event_src"][0, 45, 0] = 2
    tr["event_dst"][0, 45, 0] = 0
    # 3) match 1 tick 15: src=0 (1 element), dst=-1 -> counter_play
    tr["event_valid"][1, 15, 0] = True
    tr["event_type"][1, 15, 0] = EVENT_REACTION
    tr["event_src"][1, 15, 0] = 0
    tr["event_dst"][1, 15, 0] = -1

    # First hits: match 0 at tick 12, match 1 at tick 24, match 2 has NO hit (or hit at invalid tick 60)
    tr["event_valid"][0, 12, 0] = True
    tr["event_type"][0, 12, 0] = EVENT_HIT
    tr["event_valid"][1, 24, 0] = True
    tr["event_type"][1, 24, 0] = EVENT_HIT
    tr["event_valid"][2, 60, 0] = True  # post-done invalid tick!
    tr["event_type"][2, 60, 0] = EVENT_HIT

    # Shrine: match 0 has EVENT_SHRINE_CAPTURE, match 1 has shrine_active & progress > 0, match 2 none
    tr["event_valid"][0, 80, 0] = True
    tr["event_type"][0, 80, 0] = EVENT_SHRINE_CAPTURE
    tr["shrine_active"][1, 40] = True
    tr["shrine_progress"][1, 40] = 0.25

    metrics = compute_behavioral_metrics_from_traces(**tr, max_ticks=t_count)
    assert isinstance(metrics, BehavioralMetrics)
    assert metrics.num_matches == 3

    # Conditional verb usage
    assert math.isclose(metrics.per_verb_conditional_usage[VERB_PRIMARY], 0.50, abs_tol=1e-9)
    assert math.isclose(metrics.per_verb_conditional_usage[VERB_DASH], 0.02, abs_tol=1e-9)
    assert math.isclose(metrics.per_verb_conditional_usage[VERB_FIRE_1], 0.01, abs_tol=1e-9)
    assert math.isclose(metrics.dead_slot_rate, 1.0 / 3.0, abs_tol=1e-9)

    # Entropy over [50, 2, 1] out of 53 uses, normalized by log(3)
    p = np.array([50.0, 2.0, 1.0]) / 53.0
    expected_ent = float(-np.sum(p * np.log(p)))
    assert math.isclose(metrics.ability_entropy_nats, expected_ent, abs_tol=1e-9)
    assert math.isclose(metrics.ability_entropy_norm, expected_ent / math.log(3.0), abs_tol=1e-9)

    # Feints: 3 baits, 2 successes (tick 20 and tick 35; tick 71 is +11 so missed)
    assert metrics.feint_bait_count == 3
    assert math.isclose(metrics.feint_bait_rate, 1.0, abs_tol=1e-9)
    assert metrics.feint_success_count == 2
    assert math.isclose(metrics.feint_success_rate, 2.0 / 3.0, abs_tol=1e-9)

    # Reactions: 3 total, 1 self_combo, 2 counter_play
    assert metrics.reaction_total == 3
    assert metrics.reaction_self_combo_count == 1
    assert metrics.reaction_counter_play_count == 2
    assert math.isclose(metrics.reaction_self_combo_frac, 1.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(metrics.reaction_counter_play_frac, 2.0 / 3.0, abs_tol=1e-9)

    # Median time to first damage: median([12, 24, 100]) = 24.0
    assert math.isclose(metrics.median_time_to_first_damage_ticks, 24.0, abs_tol=1e-9)

    # Shrine contest rate: 2 / 3
    assert math.isclose(metrics.shrine_contest_rate, 2.0 / 3.0, abs_tol=1e-9)

    # JSON serializable
    json.dumps(metrics.to_dict())


def test_evaluate_15x15_round_robin_smoke():
    net_cfg = NetworkConfig(d_model=16, num_heads=2, num_attn_layers=1, gru_hidden=16)
    params = init_rl_params(jax.random.PRNGKey(0), net_cfg)

    res = evaluate_15x15_round_robin(
        params.actor,
        net_config=net_cfg,
        matches_per_pair=1,
        max_ticks=20,
        seed=7,
        batch_size=75,
    )
    assert isinstance(res, Eval15x15Result)
    assert res.win_matrix.shape == (15, 15)
    np.testing.assert_allclose(res.win_matrix + res.win_matrix.T, np.ones((15, 15)), atol=1e-9)
    np.testing.assert_allclose(np.diag(res.win_matrix), np.full(15, 0.5), atol=1e-9)

    assert res.nash_weights.shape == (15,)
    assert math.isclose(float(np.sum(res.nash_weights)), 1.0, abs_tol=1e-7)
    assert 1 <= res.nash_support_size <= 15
    assert res.nash_exploitability < 1e-6
    assert res.elo_ratings.shape == (15,)
    assert np.all(np.isfinite(res.elo_ratings))
    assert len(res.loadout_names) == 15
    assert res.behavioral.num_matches == 225

    serialized = json.dumps(res.to_dict())
    assert len(serialized) > 100


def test_evaluate_vs_anchors_smoke():
    net_cfg = NetworkConfig(d_model=16, num_heads=2, num_attn_layers=1, gru_hidden=16)
    params = init_rl_params(jax.random.PRNGKey(1), net_cfg)
    anchor_params = init_rl_params(jax.random.PRNGKey(2), net_cfg)

    report = evaluate_vs_anchors(
        params,
        anchors={"dummy_bot": dummy_bot_action, "self_clone": anchor_params},
        net_config=net_cfg,
        matches_per_anchor=4,
        max_ticks=20,
        seed=11,
        anchor_elos={"dummy_bot": 1200.0, "self_clone": 1500.0},
    )
    assert set(report["per_anchor_win_rate"].keys()) == {"dummy_bot", "self_clone"}
    assert report["total_matches"] == 8
    assert 0.0 <= report["overall_win_rate"] <= 1.0
    assert math.isfinite(report["estimated_elo"])
    json.dumps(report)


def test_curate_top_drama_replays_smoke(tmp_path: Path):
    net_cfg = NetworkConfig(d_model=16, num_heads=2, num_attn_layers=1, gru_hidden=16)
    params = init_rl_params(jax.random.PRNGKey(3), net_cfg)
    opp_params = init_rl_params(jax.random.PRNGKey(4), net_cfg)

    specs = [
        {"label": "vs_dummy", "policy_fn": dummy_bot_action, "seed": 1},
        {"label": "vs_clone", "actor_params": opp_params, "seed": 2},
        {"label": "vs_self", "actor_params": params.actor, "seed": 3},
    ]
    curated = curate_top_drama_replays(
        params,
        specs,
        top_k=2,
        net_config=net_cfg,
        max_ticks=20,
        seed=0,
        output_dir=tmp_path,
    )
    assert len(curated) == 2
    assert all(isinstance(c, CuratedReplay) for c in curated)
    assert curated[0].drama_score >= curated[1].drama_score
    for c in curated:
        assert c.output_path is not None
        assert c.output_path.exists()
        loaded = load_kxr(c.output_path)
        assert loaded.header["drama_metrics"]["composite_drama_score"] == c.drama_score


def test_estimate_elo_against_fixed_anchors_exact_8_of_8():
    elo = _estimate_elo_against_fixed_anchors(
        wins_vs_anchor=np.array([8.0]),
        games_vs_anchor=np.array([8.0]),
        anchor_elos=np.array([1500.0]),
        prior_games=1e-2,
    )
    expected_analytical = 1500.0 + 400.0 * math.log10((8.0 + 0.005) / 0.005)
    assert abs(elo - expected_analytical) < 1e-3


def test_reaction_classification_element_pair_aware():
    # Match 0: slot 0 is Water+Air, triggers REACTION_FIRESTORM (Fire+Air) -> counter_play
    # Match 1: slot 0 is Fire+Air, triggers REACTION_FIRESTORM (Fire+Air) -> self_combo
    tr = _make_empty_traces(2, 20)
    tr["element_mask"][0, 0] = [False, True, False, True]  # Water + Air
    tr["element_mask"][1, 0] = [True, False, False, True]  # Fire + Air
    tr["event_reaction_id"] = np.zeros((2, 20, MAX_EVENTS_PER_TICK), dtype=np.uint8)

    for m_idx in range(2):
        tr["event_valid"][m_idx, 5, 0] = True
        tr["event_type"][m_idx, 5, 0] = EVENT_REACTION
        tr["event_src"][m_idx, 5, 0] = 0
        tr["event_dst"][m_idx, 5, 0] = -1
        tr["event_reaction_id"][m_idx, 5, 0] = REACTION_FIRESTORM

    metrics = compute_behavioral_metrics_from_traces(**tr, max_ticks=20)
    assert metrics.reaction_total == 2
    assert metrics.reaction_self_combo_count == 1
    assert metrics.reaction_counter_play_count == 1
    assert math.isclose(metrics.reaction_self_combo_frac, 0.5, abs_tol=1e-9)
    assert math.isclose(metrics.reaction_counter_play_frac, 0.5, abs_tol=1e-9)


def test_hp_dropped_without_event_hit_captured_in_ttfd():
    # Match 0: hp_dropped at tick 7 without EVENT_HIT (guarded chip damage / zone DoT)
    # Match 1: EVENT_HIT at tick 15 (no hp_dropped entry)
    # Match 2: hp_dropped only on invalid post-done tick 40 -> falls back to max_ticks=50
    tr = _make_empty_traces(3, 50)
    tr["valid_tick"][2, 30:] = False
    hp_dropped = np.zeros((3, 50), dtype=bool)
    hp_dropped[0, 7] = True
    hp_dropped[2, 40] = True  # post-done invalid tick
    tr["hp_dropped"] = hp_dropped

    tr["event_valid"][1, 15, 0] = True
    tr["event_type"][1, 15, 0] = EVENT_HIT

    metrics = compute_behavioral_metrics_from_traces(**tr, max_ticks=50)
    # First-damage ticks: [7, 15, 50] -> median = 15.0
    assert math.isclose(metrics.median_time_to_first_damage_ticks, 15.0, abs_tol=1e-9)


def test_behavioral_metrics_duration_ko_and_timeout_rates():
    # 3 matches, max_ticks=50:
    # Match 0: KO at tick 20 (valid_tick[0, 21:] = False, EVENT_KO at tick 20) -> duration 21
    # Match 1: Timeout at tick 50 (all 50 ticks valid, no KO) -> duration 50
    # Match 2: KO on final tick 49 (all 50 ticks valid, any_fighter_dead at tick 49) -> duration 50
    tr = _make_empty_traces(3, 50)
    tr["valid_tick"][0, 21:] = False
    tr["event_valid"][0, 20, 0] = True
    tr["event_type"][0, 20, 0] = EVENT_KO
    any_dead = np.zeros((3, 50), dtype=bool)
    any_dead[2, 49] = True
    tr["any_fighter_dead"] = any_dead

    metrics = compute_behavioral_metrics_from_traces(**tr, max_ticks=50)
    assert math.isclose(metrics.mean_match_duration_ticks, (21.0 + 50.0 + 50.0) / 3.0, abs_tol=1e-9)
    assert math.isclose(metrics.ko_rate, 2.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(metrics.timeout_rate, 1.0 / 3.0, abs_tol=1e-9)

    serialized = metrics.to_dict()
    assert math.isclose(serialized["mean_match_duration_ticks"], metrics.mean_match_duration_ticks)
    assert math.isclose(serialized["ko_rate"], metrics.ko_rate)
    assert math.isclose(serialized["timeout_rate"], metrics.timeout_rate)


def test_evaluate_specialist_vs_dummy_smoke():
    net_cfg = NetworkConfig(d_model=16, num_heads=2, num_attn_layers=1, gru_hidden=16)
    params = init_rl_params(jax.random.PRNGKey(5), net_cfg)
    report = evaluate_specialist_vs_dummy(
        params.actor,
        dummy_bot_action,
        specialist_mask=1,
        net_config=net_cfg,
        matches_per_opponent=2,
        max_ticks=20,
        seed=9,
    )
    assert report["specialist_mask"] == 1
    assert report["total_matches"] == 8
    assert 0.0 <= report["win_rate"] <= 1.0
    assert len(report["per_opponent_win_rate"]) == 4
    assert "mean_match_duration_ticks" in report["behavioral"]
    assert "ko_rate" in report["behavioral"]
    assert "timeout_rate" in report["behavioral"]
    json.dumps(report)
