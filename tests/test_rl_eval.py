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
    EVENT_CAST_RELEASE,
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


def test_sparring_bot_aim_strafe_dodge_and_masks():
    import jax.numpy as jnp
    from kinetix.rl.rollout import sparring_bot_action
    from kinetix.sim.config import POLAR_AIM_CENTER_BIN, curriculum_env_config
    from kinetix.sim.env import make_element_masks_1v1, reset
    from kinetix.sim.obs import get_action_mask

    state = reset(jax.random.PRNGKey(41), make_element_masks_1v1(1, 1), config=curriculum_env_config("stage0"))
    pos = jnp.array([[-3., 0., 0.], [0., 0., 0.], [3., 0., 0.], [0., 0., 0.]], dtype=jnp.float32)
    state = state._replace(fighters=state.fighters._replace(pos=pos, vel=jnp.zeros_like(pos), los_mask=jnp.ones((4, 4), dtype=bool)))
    run = jax.jit(sparring_bot_action)
    mask = get_action_mask(state)
    action = run(state, mask, jax.random.PRNGKey(0))
    assert int(action.aim[0]) == POLAR_AIM_CENTER_BIN
    assert int(action.move[0]) == 3
    assert int(run(state._replace(tick=jnp.int32(25)), mask, jax.random.PRNGKey(1)).move[0]) == 7
    moving_target = state._replace(fighters=state.fighters._replace(vel=state.fighters.vel.at[2, 1].set(5.0)))
    assert int(run(moving_target, mask, jax.random.PRNGKey(1)).aim[0]) > POLAR_AIM_CENTER_BIN
    hidden_target = state._replace(fighters=state.fighters._replace(los_mask=state.fighters.los_mask.at[0, 2].set(False)))
    assert int(run(hidden_target, mask, jax.random.PRNGKey(1)).verb[0]) == VERB_IDLE
    p = state.projectiles
    state = state._replace(projectiles=p._replace(active=p.active.at[0].set(True), team=p.team.at[0].set(1), pos=p.pos.at[0].set(jnp.array([0., 0., 0.])), vel=p.vel.at[0].set(jnp.array([-20., 0., 0.]))))
    action = run(state, mask, jax.random.PRNGKey(2))
    assert int(action.verb[0]) == VERB_DASH
    assert int(action.move[0]) in (3, 7)
    guard_mask = mask._replace(verb=mask.verb.at[:, VERB_DASH].set(False))
    assert int(run(state, guard_mask, jax.random.PRNGKey(3)).verb[0]) == VERB_GUARD_OR_CANCEL
    # Arbitrary legal heads exercise fallback selection, including a masked center aim.
    restricted = jax.tree.map(lambda x: jnp.zeros_like(x).at[:, -1].set(True), mask)
    for tested_mask in (mask, guard_mask, restricted):
        out = run(state, tested_mask, jax.random.PRNGKey(4))
        for values, allowed in zip(out, tested_mask):
            assert np.isfinite(values).all()
            assert np.asarray(allowed)[np.arange(4), np.asarray(values)].all()
    batch = jax.tree.map(lambda x: jnp.stack([x, x]), state)
    batched = jax.jit(jax.vmap(sparring_bot_action))(batch, jax.tree.map(lambda x: jnp.stack([x, x]), mask), jax.random.split(jax.random.PRNGKey(5), 2))
    assert batched.aim.shape == (2, 4)


def test_sparring_bot_beats_dummy():
    import jax.numpy as jnp
    from kinetix.rl.rollout import sparring_bot_action
    from kinetix.sim.config import curriculum_env_config
    from kinetix.sim.env import make_element_masks_1v1, reset, step
    from kinetix.sim.obs import get_action_mask

    cfg = curriculum_env_config("stage0")
    elements = jnp.stack([make_element_masks_1v1(k, k) for k in (1, 2, 4, 8)] * 2)
    teams = jnp.array([0] * 4 + [1] * 4)

    @jax.jit
    def tournament():
        initial = jax.vmap(reset, in_axes=(0, 0, None, None))(jax.random.split(jax.random.PRNGKey(72), 8), elements, jnp.array([True, False, True, False]), cfg)
        def macro(st, _):
            masks = jax.vmap(get_action_mask)(st)
            keys = jax.random.split(jax.random.PRNGKey(0), 8)
            a = jax.vmap(sparring_bot_action)(st, masks, keys)
            b = jax.vmap(dummy_bot_action)(st, masks, keys)
            action = jax.tree.map(lambda x, y: jnp.where(st.fighters.team == teams[:, None], x, y), a, b)
            def tick(s, i):
                act = action._replace(verb=jnp.where(i == 0, action.verb, 0))
                nxt, _, _, _ = jax.vmap(step, in_axes=(0, 0, None))(s, act, cfg)
                return nxt, None
            return jax.lax.scan(tick, st, jnp.arange(2))[0], None
        return jax.lax.scan(macro, initial, None, length=300)[0]

    final = tournament()
    assert np.isfinite(final.fighters.pos).all()
    assert np.mean(np.asarray(final.winner_team) == np.asarray(teams)) >= 0.75


def test_behavioral_shot_and_movement_metrics():
    tr = _make_empty_traces(1, 4)
    tr["active_alive"][:] = False
    tr["active_alive"][:, :, 0] = True
    tr["event_ability_id"] = np.full_like(tr["event_type"], VERB_PRIMARY)
    tr["actions_move"] = np.zeros((1, 4, 4), dtype=np.int32)
    tr["actions_move"][0, :, 0] = [1, 3, 3, 0]
    tr["cast_aim"] = np.full((1, 4, 4), np.pi / 6)
    tr["ref_ang"] = np.zeros((1, 4, 4))
    tr["airborne"] = np.zeros((1, 4, 4), dtype=bool)
    tr["airborne"][0, 0, 0] = True
    tr["nearest_enemy_los"] = np.ones((1, 4, 4), dtype=bool)
    tr["nearest_enemy_los"][0, 0, 0] = False
    for tick, kind, dst in ((0, EVENT_CAST_RELEASE, -1), (1, EVENT_HIT, 2), (2, EVENT_REACTION, 2), (3, EVENT_REACTION, -1)):
        tr["event_valid"][0, tick, 0] = True
        tr["event_type"][0, tick, 0] = kind
        tr["event_src"][0, tick, 0] = 0
        tr["event_dst"][0, tick, 0] = dst
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.hit_rate == 1.0
    assert metrics.median_aim_err_deg == pytest.approx(30.0)
    assert metrics.sharp_flip_rate == 0.5
    assert metrics.airborne_pct == 0.25
    assert metrics.pillar_block_rate == 1.0
    assert metrics.enemy_hit_reaction_count == 1
    assert metrics.self_combo_reaction_count == 0
    assert metrics.to_dict()["hit_rate"] == 1.0
    tr["active_alive"][0, 1, 0] = False
    assert compute_behavioral_metrics_from_traces(**tr).hit_rate == 1.0
    tr["valid_tick"][:] = False
    empty = compute_behavioral_metrics_from_traces(**tr)
    assert empty.hit_rate == empty.airborne_pct == empty.sharp_flip_rate == 0.0


def test_height_and_decision_flip_metrics_ignore_invalid_slots():
    tr = _make_empty_traces(1, 6)
    tr["active_alive"][:] = False
    tr["active_alive"][:, :, 0] = True
    tr["actions_move"] = np.ones((1, 6, 4), dtype=np.int32)
    tr["actions_move"][0, :, 0] = [1, 1, 5, 5, 1, 1]
    tr["pos_z"] = np.full((1, 6, 4), 99.0)
    tr["pos_z"][0, :, 0] = [0, 1, 2, 3, 4, 100]
    tr["valid_tick"][0, -1] = False
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.air_z_max == 4.0
    assert metrics.sharp_flip_rate == 0.5
    assert metrics.sharp_flip_rate_10hz == 1.0
    assert metrics.to_dict()["air_z_max"] == 4.0
    short = _make_empty_traces(1, 1)
    short["actions_move"] = np.ones((1, 1, 4), dtype=np.int32)
    assert compute_behavioral_metrics_from_traces(**short).sharp_flip_rate_10hz == 0.0
    tr["valid_tick"][:] = False
    assert compute_behavioral_metrics_from_traces(**tr).air_z_max == 0.0


def test_loadout_gate_real_rollouts_are_serializable():
    from kinetix.rl.eval import evaluate_loadout_gate
    from kinetix.sim.config import curriculum_env_config

    net = NetworkConfig(d_model=16, num_heads=2, num_attn_layers=1, gru_hidden=16)
    params = init_rl_params(jax.random.PRNGKey(22), net)
    report = evaluate_loadout_gate(
        params.actor, curriculum_env_config("stage0"), (1, 8), net_config=net,
        matches_per_loadout=3, max_ticks=4, temperature=0.0,
    )
    assert set(report["per_loadout"]) == {"1", "8"}
    assert report["overall"]["matches"] == 6
    for result in [report["overall"], *report["per_loadout"].values()]:
        assert result["win_rate"] + result["draw_rate"] + result["loss_rate"] == pytest.approx(1)
        assert result["behavioral"]["num_matches"] == result["matches"]
        assert result["behavioral"]["air_z_max"] >= 0
        assert 0 <= result["behavioral"]["sharp_flip_rate_10hz"] <= 1
    json.dumps(report, allow_nan=False)


def test_anchor_eval_samples_only_selected_loadouts(monkeypatch):
    from kinetix.rl import eval as evaluator

    seen = []
    def run(actor, opponent, elements, *, actor_team, **kwargs):
        masks = np.sum(np.asarray(elements) * (1 << np.arange(4)), axis=-1)
        assert np.isin(masks, [1, 2, 4, 8]).all()
        seen.append(actor_team)
        return np.full(len(elements), actor_team)
    monkeypatch.setattr(evaluator, "_run_batch_rollouts_actor_vs_policy_fn", run)
    report = evaluate_vs_anchors({}, {"bot": dummy_bot_action}, matches_per_anchor=5,
                                 loadout_masks=(1, 2, 4, 8), max_ticks=4)
    assert seen == [0, 1]
    assert report["overall_win_rate"] == 1.0
    assert report["total_matches"] == 5


def test_anchor_elo_calibration_shifts_candidate_rating(monkeypatch):
    from kinetix.rl import eval as evaluator

    def draws(actor, opponent, elements, **kwargs):
        return np.full(len(elements), -1)
    monkeypatch.setattr(evaluator, "_run_batch_rollouts_actor_vs_policy_fn", draws)
    baseline = evaluate_vs_anchors({}, {"bot": dummy_bot_action}, matches_per_anchor=4, max_ticks=1)
    calibrated = evaluate_vs_anchors({}, {"bot": dummy_bot_action}, matches_per_anchor=4,
                                     max_ticks=1, anchor_elos={"bot": 1750.0})
    assert baseline["estimated_elo"] == pytest.approx(1500.0)
    assert calibrated["estimated_elo"] == pytest.approx(1750.0)
    assert calibrated["anchor_elos"] == {"bot": 1750.0}


@pytest.mark.parametrize("rating", [float("nan"), float("inf"), -float("inf")])
def test_anchor_eval_rejects_nonfinite_ratings_before_rollouts(monkeypatch, rating):
    from kinetix.rl import eval as evaluator

    monkeypatch.setattr(evaluator, "_run_batch_rollouts_actor_vs_policy_fn",
                        lambda *_a, **_kw: pytest.fail("Invalid calibration must fail before rollouts"))
    with pytest.raises(ValueError, match="must be finite"):
        evaluate_vs_anchors({}, {"bot": dummy_bot_action}, anchor_elos={"bot": rating})


def test_aim_metrics_exclude_unaimed_and_self_targeted_casts():
    from kinetix.sim.config import VERB_AIR_2, VERB_EARTH_3

    tr = _make_empty_traces(1, 4)
    tr["event_ability_id"] = np.zeros_like(tr["event_type"])
    tr["cast_range_tier"] = np.zeros((1, 4, 4), dtype=np.uint8)
    tr["cast_aim"] = np.full((1, 4, 4), np.pi)
    tr["cast_aim"][0, :2, 0] = np.pi / 6
    tr["ref_ang"] = np.zeros((1, 4, 4))
    tr["nearest_enemy_los"] = np.zeros((1, 4, 4), dtype=bool)
    tr["nearest_enemy_los"][0, 0, 0] = True
    for tick, verb, tier in ((0, VERB_PRIMARY, 0), (1, VERB_AIR_2, 1), (2, VERB_AIR_2, 0), (3, VERB_EARTH_3, 1)):
        tr["event_valid"][0, tick, 0] = True
        tr["event_type"][0, tick, 0] = EVENT_CAST_RELEASE
        tr["event_src"][0, tick, 0] = 0
        tr["event_ability_id"][0, tick, 0] = verb
        tr["cast_range_tier"][0, tick, 0] = tier
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.median_aim_err_deg == pytest.approx(30.0)
    assert metrics.pillar_block_rate == 0.5


def test_self_combo_count_requires_reaction_elements_and_respects_scope():
    tr = _make_empty_traces(2, 2)
    tr["element_mask"][:, 0, 0] = True
    tr["element_mask"][0, 0, 3] = True
    tr["event_reaction_id"] = np.full_like(tr["event_type"], REACTION_FIRESTORM)
    tr["event_valid"][:, :, 0] = True
    tr["event_type"][:, :, 0] = EVENT_REACTION
    tr["event_src"][:, :, 0] = 0
    tr["event_dst"][:, 0, 0] = -1
    tr["event_dst"][:, 1, 0] = 2
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.self_combo_reaction_count == 2
    assert metrics.enemy_hit_reaction_count == 2
    tr["fighter_mask"] = np.array([[False, False, True, False]] * 2)
    assert compute_behavioral_metrics_from_traces(**tr).self_combo_reaction_count == 0


def test_greedy_sampling_and_eval_are_deterministic():
    import jax.numpy as jnp
    from kinetix.rl.networks import PolicyLogits, sample_action
    from kinetix.rl.eval import _get_actor_vs_policy_fn_jit
    from kinetix.rl.rollout import sparring_bot_action
    from kinetix.sim.config import curriculum_env_config
    from kinetix.sim.env import make_element_masks_1v1, reset
    from kinetix.sim.obs import get_action_mask

    cfg = curriculum_env_config("stage0")
    elements = make_element_masks_1v1(1, 2)
    st = reset(jax.random.PRNGKey(81), elements, config=cfg)
    mask = get_action_mask(st)
    logits = PolicyLogits(*(jnp.broadcast_to(jnp.arange(x.shape[-1], dtype=jnp.float32), x.shape) for x in mask))
    a, _, _ = sample_action(jax.random.PRNGKey(1), logits, mask, temperature=0.0)
    b, _, _ = sample_action(jax.random.PRNGKey(2), logits, mask, temperature=0.0)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    for values, allowed, chosen in zip(logits, mask, a):
        expected = np.argmax(np.where(np.asarray(allowed), np.asarray(values), -1e9), axis=-1)
        # Non-ground verbs deliberately canonicalize the unused range head to zero.
        if chosen is not a.range_tier:
            np.testing.assert_array_equal(chosen, expected)
        else:
            assert int(chosen[0]) == int(expected[0])
    net = NetworkConfig(d_model=24, num_heads=2, num_attn_layers=1, gru_hidden=32)
    params = init_rl_params(jax.random.PRNGKey(83), net)
    run = _get_actor_vs_policy_fn_jit(net, 64, (True, False, True, False), sparring_bot_action, return_traces=True, eval_temperature=0.0)
    first = run(params.actor, jnp.int32(0), cfg, elements[None], jax.random.PRNGKey(84))
    second = run(params.actor, jnp.int32(0), cfg, elements[None], jax.random.PRNGKey(84))
    for x, y in zip(jax.tree.leaves(first), jax.tree.leaves(second)):
        np.testing.assert_array_equal(x, y)
    traces = first[1]
    releases = np.asarray(traces["event_valid"]) & (np.asarray(traces["event_type"]) == EVENT_CAST_RELEASE)
    assert releases.any()
    assert releases[1::2].any()
    assert traces["cast_aim"].shape == (64, 1, 4)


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


@pytest.mark.parametrize("kind,expected_pillar,expected_steam", [(3, False, True), (2, False, False), (None, True, False)])
def test_los_components_and_block_rates(kind, expected_pillar, expected_steam):
    import jax.numpy as jnp
    from kinetix.sim.env import make_element_masks_1v1, reset
    from kinetix.sim.physics import compute_los_components, compute_los_matrix

    state = reset(jax.random.PRNGKey(1), make_element_masks_1v1(1, 1))
    fighters = state.fighters._replace(pos=state.fighters.pos.at[0].set(jnp.array([5., 5.5, 0.])).at[2].set(jnp.array([10., 5.5, 0.])))
    pillars, zones = state.pillars, state.zones
    if kind is not None:
        pillars = pillars._replace(active=jnp.zeros_like(pillars.active))
        zones = zones._replace(active=zones.active.at[0].set(True), kind=zones.kind.at[0].set(kind),
                              pos=zones.pos.at[0].set(jnp.array([7.5, 5.5, 0.])),
                              radius=zones.radius.at[0].set(1.), height=zones.height.at[0].set(2.4))
    los, pillar, steam = jax.jit(compute_los_components)(fighters, pillars, zones)
    np.testing.assert_array_equal(los, compute_los_matrix(fighters, pillars, zones))
    assert not bool(los[0, 2])
    assert bool(pillar[0, 2]) == expected_pillar
    assert bool(steam[0, 2]) == expected_steam
    assert not np.asarray(pillar)[1].any() and not np.asarray(steam)[1].any()
    tr = _make_empty_traces(1, 2)
    tr["event_valid"][0, 0, 0] = True
    tr["event_type"][0, 0, 0] = EVENT_CAST_RELEASE
    tr["event_src"][0, 0, 0] = 0
    tr["event_ability_id"] = np.full_like(tr["event_type"], VERB_PRIMARY)
    tr["nearest_enemy_los"] = np.zeros((1, 2, 4), dtype=bool)
    tr["nearest_enemy_pillar_blocked"] = np.full((1, 2, 4), bool(pillar[0, 2]))
    tr["nearest_enemy_steam_blocked"] = np.full((1, 2, 4), bool(steam[0, 2]))
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.pillar_block_rate == float(expected_pillar)
    assert metrics.steam_block_rate == float(expected_steam)
    assert metrics.to_dict()["steam_block_rate"] == float(expected_steam)


@pytest.mark.parametrize("reaction", [VERB_DASH, VERB_GUARD_OR_CANCEL])
def test_scoped_feints_count_opponent_verb_reactions(reaction):
    tr = _make_empty_traces(1, 4)
    tr["fighter_mask"] = np.array([[True, False, False, False]])
    for tick, src in ((0, 2), (1, 0)):
        tr["event_valid"][0, tick, 0] = True
        tr["event_type"][0, tick, 0] = EVENT_FEINT_CANCEL
        tr["event_src"][0, tick, 0] = src
    tr["actions_verb"][0, 2, 2] = reaction
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.feint_bait_count == metrics.feint_success_count == 1
    tr["active_alive"][0, 2, 2] = False
    assert compute_behavioral_metrics_from_traces(**tr).feint_success_count == 0


def test_storm_finish_uses_last_valid_tick():
    tr = _make_empty_traces(3, 4)
    tr["valid_tick"][0, 2:] = False
    tr["storm_active"] = np.array([[False, True, False, False], [False, False, True, False], [False, False, False, True]])
    metrics = compute_behavioral_metrics_from_traces(**tr)
    assert metrics.storm_finish_rate == pytest.approx(2 / 3)
    assert metrics.to_dict()["storm_finish_rate"] == pytest.approx(2 / 3)
    tr["valid_tick"][:] = False
    assert compute_behavioral_metrics_from_traces(**tr).storm_finish_rate == 0.0
    del tr["storm_active"]
    assert compute_behavioral_metrics_from_traces(**tr).storm_finish_rate == 0.0


def test_tick_trace_storm_stacks_as_match_tick_bool():
    import jax.numpy as jnp
    from types import SimpleNamespace
    from kinetix.rl.eval import _build_tick_trace, _merge_behavioral_traces
    from kinetix.sim.config import default_config, SHRINE_POS
    from kinetix.sim.env import make_element_masks_1v1, reset
    from kinetix.sim.obs import get_action_mask
    from kinetix.sim.types import empty_tick_events

    cfg = default_config()
    state = reset(jax.random.PRNGKey(1), make_element_masks_1v1(1, 1), config=cfg)
    mask = get_action_mask(state)
    action = dummy_bot_action(state, mask, jax.random.PRNGKey(2))
    batch = lambda tree: jax.tree.map(lambda x: jnp.stack([x, x]), tree)
    st = batch(state)
    nxt = st._replace(objectives=st.objectives._replace(storm_active=jnp.array([True, False])))
    trace = _build_tick_trace(st, nxt, batch(mask), batch(action), SimpleNamespace(events=batch(empty_tick_events())),
                              jnp.ones(2, dtype=bool), jnp.array(SHRINE_POS), cfg)
    converted = {k: np.stack([np.asarray(v), np.asarray(v)], axis=1) for k, v in trace.items()}
    merged = _merge_behavioral_traces([converted, converted])
    assert merged["storm_active"].shape == (4, 2)
    assert merged["storm_active"].dtype == np.bool_
    np.testing.assert_array_equal(merged["storm_active"][:, -1], [True, False, True, False])
    for key in ("nearest_enemy_pillar_blocked", "nearest_enemy_steam_blocked"):
        assert merged[key].shape == (4, 2, 4)
        assert merged[key].dtype == np.bool_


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
