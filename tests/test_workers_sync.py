"""Offline unit and concurrency tests for workers, HF CAS sync, Kaggle templates, and Colab launcher."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from kinetix.workers.hf_sync import (
    CASConflictError,
    FileCommitOp,
    HfHubBackend,
    InMemoryHubBackend,
    LeagueRegistryClient,
)
from kinetix.workers.train_worker import compute_deadline, parse_args

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import colab_run  # noqa: E402

REPO_ID = "miles2542/kinetix-rl-arena-artifacts"


def test_exploiter_target_pins_exact_snapshot(tmp_path, monkeypatch):
    import jax.numpy as jnp
    import numpy as np
    from kinetix.workers import train_worker as worker

    args = parse_args(["--mode", "exploiter", "--exploiter-target", "older", "--pool-size", "2", "--work-dir", str(tmp_path)])
    reg = {"snapshots": {"older": {"mode": "specialist", "remote_prefix": "old", "created_at": "1"},
                         "newer": {"mode": "joint", "remote_prefix": "new", "created_at": "2"}}}
    monkeypatch.setattr(worker, "_download_actor_from_registry", lambda _, prefix, __: Path(prefix))
    monkeypatch.setattr(worker, "load_actor_weights", lambda path, _: {"w": jnp.array([1. if str(path) == "old" else 2.])})
    pool = worker._build_league_pool(args, {"w": jnp.array([0.])}, object(), reg)
    assert pool.snapshot_ids == ("older", "newer")
    assert bool(pool.anchor_mask[0]) is True
    np.testing.assert_array_equal(pool.actor_params["w"][0], [1.])
    args.exploiter_target = "missing"
    with pytest.raises(ValueError, match="not found in registry"):
        worker._build_league_pool(args, {}, object(), reg)
    with pytest.raises(ValueError, match="not found in registry"):
        worker._build_league_pool(args, {}, None, None)


def test_eval_registry_opponents_exclude_self_and_cap_at_eight(tmp_path, monkeypatch):
    from kinetix.workers import train_worker as worker

    args = parse_args(["--mode", "eval", "--snapshot-id", "self", "--work-dir", str(tmp_path)])
    registry = LeagueRegistryClient(f"local://{tmp_path / 'hub'}", namespace="test")
    registry.register_snapshot("self", {"mode": "joint", "remote_prefix": "self"})
    modes = ["specialist", "anchor", "joint", "exploiter", "other", "other", "joint", "joint", "joint", "joint"]
    for i, mode in enumerate(modes):
        registry.register_snapshot(f"opponent_{i}", {"mode": mode, "remote_prefix": f"opponent_{i}",
                                                   "step": i, "specialist_mask": 1,
                                                   "is_anchor": i == 4, "is_exploiter": i == 5})
    monkeypatch.setattr(worker, "init_rl_params", lambda *_: SimpleNamespace(actor={}))
    monkeypatch.setattr(worker, "_download_actor_from_registry", lambda _, prefix, __: Path(prefix))
    monkeypatch.setattr(worker, "load_actor_weights", lambda path, _: str(path))
    anchors, masks, elos = worker._load_specialist_anchors_from_registry(args, None, registry)
    assert len(anchors) == 8 and "self" not in anchors
    assert anchors.keys() == {f"opponent_{i}" for i in range(2, 10)}
    assert masks == {}
    assert elos == {}
    args.mode = "joint"
    anchors, _, _ = worker._load_specialist_anchors_from_registry(args, None, registry)
    assert anchors == {"opponent_4": "opponent_4"}


@pytest.mark.parametrize("source", ["no_registry", "missing", "unavailable", "checkpoint_conflict"])
def test_explicit_eval_snapshot_never_falls_back(tmp_path, monkeypatch, source):
    from kinetix.workers import train_worker as worker

    args = parse_args(["--mode", "eval", "--snapshot-id", "requested", "--work-dir", str(tmp_path)])
    registry = LeagueRegistryClient("test", backend=InMemoryHubBackend())
    monkeypatch.setattr(worker, "init_rl_params", lambda *_: object())
    monkeypatch.setattr(worker, "_load_params_from_local_dir", lambda *_: pytest.fail("Unrelated checkpoint loaded"))
    monkeypatch.setattr(worker, "load_checkpoint", lambda *_: pytest.fail("Latest checkpoint loaded"))
    latest = tmp_path / "checkpoints/latest/joint"
    latest.mkdir(parents=True)
    (latest / "params.msgpack").write_bytes(b"unrelated")
    if source == "no_registry":
        registry = None
        error, message = ValueError, "without a registry"
    elif source == "checkpoint_conflict":
        args.checkpoint_dir = latest
        error, message = ValueError, "identity would be ambiguous"
    elif source == "missing":
        error, message = ValueError, "not found in registry"
    else:
        registry.register_snapshot("requested", {"mode": "joint", "remote_prefix": "missing"})
        error, message = FileNotFoundError, "No loadable weights"
    with pytest.raises(error, match=message):
        worker._load_eval_params(args, None, registry)


def test_eval_snapshot_actor_only_and_random_default(tmp_path, monkeypatch):
    from kinetix.workers import train_worker as worker
    from kinetix.rl.networks import RLParams

    template = RLParams(actor={"fresh": 1}, critic={"fresh": 2})
    monkeypatch.setattr(worker, "init_rl_params", lambda *_: template)
    args = parse_args(["--mode", "eval", "--work-dir", str(tmp_path)])
    assert worker._load_eval_params(args, None, None) is template
    registry = LeagueRegistryClient("test", backend=InMemoryHubBackend())
    registry.register_snapshot("requested", {"mode": "specialist", "remote_prefix": "snap"})
    monkeypatch.setattr(worker, "_download_checkpoint_from_registry", lambda *_: False)
    monkeypatch.setattr(worker, "_download_train_state_from_registry", lambda *_: None)
    monkeypatch.setattr(worker, "_download_actor_from_registry", lambda *_: Path("actor.msgpack"))
    monkeypatch.setattr(worker, "load_actor_weights", lambda *_: {"trained": 3})
    args.snapshot_id = "requested"
    loaded = worker._load_eval_params(args, None, registry)
    assert loaded.actor == {"trained": 3}
    assert loaded.critic is template.critic
    assert args._eval_snapshot_id == "requested"


def test_training_rejects_reusing_a_rated_snapshot_before_initialization(tmp_path):
    from kinetix.workers import train_worker as worker

    args = parse_args(["--mode", "joint", "--snapshot-id", "rated", "--work-dir", str(tmp_path)])
    registry = LeagueRegistryClient(f"local://{tmp_path / 'hub'}", namespace="test")
    registry.register_snapshot("rated", {"mode": "joint", "estimated_elo": 1700.0})
    before, revision = registry.load_registry()
    with pytest.raises(ValueError, match="Snapshot ID already registered"):
        worker._run_league_train(args, None, registry, float("inf"))
    after, after_revision = registry.load_registry()
    assert after == before and after_revision == revision


def test_snapshot_elo_freezes_first_finite_anchor_estimate(tmp_path, monkeypatch):
    from kinetix.workers import train_worker as worker

    registry = LeagueRegistryClient("test", backend=InMemoryHubBackend())
    for sid, rating in [("rated", 1732.0), ("legacy", None), ("invalid", float("nan"))]:
        registry.register_snapshot(sid, {"mode": "specialist", "is_anchor": True,
                                         "remote_prefix": sid, "specialist_mask": 1,
                                         "estimated_elo": rating})
    report = {"estimated_elo": 1620.0, "total_matches": 8}
    worker._persist_snapshot_elo(registry, "rated", report)
    worker._persist_snapshot_elo(registry, "legacy", report)
    worker._persist_snapshot_elo(registry, "legacy", {**report, "estimated_elo": 1900.0})
    worker._persist_snapshot_elo(registry, "invalid", {**report, "estimated_elo": float("inf")})
    worker._persist_snapshot_elo(registry, "unknown", report)
    args = parse_args(["--mode", "joint", "--snapshot-id", "legacy", "--work-dir", str(tmp_path)])
    monkeypatch.setattr(worker, "init_rl_params", lambda *_: SimpleNamespace(actor={}))
    monkeypatch.setattr(worker, "_download_actor_from_registry", lambda _, prefix, __: Path(prefix))
    monkeypatch.setattr(worker, "load_actor_weights", lambda path, _: str(path))
    anchors, masks, elos = worker._load_specialist_anchors_from_registry(args, None, registry)
    assert anchors.keys() == {"rated", "invalid"}
    assert masks == {"rated": 1, "invalid": 1}
    assert elos == {"rated": 1732.0}
    snapshots = registry.load_registry()[0]["snapshots"]
    assert snapshots["legacy"]["estimated_elo"] == 1620.0
    assert "unknown" not in snapshots


def test_inline_joint_eval_passes_stored_anchor_elos(tmp_path, monkeypatch):
    from kinetix.rl import eval as evaluator
    from kinetix.sim.config import default_config
    from kinetix.workers import train_worker as worker

    args = parse_args(["--mode", "joint", "--eval-greedy", "--work-dir", str(tmp_path)])
    registry = LeagueRegistryClient("test", backend=InMemoryHubBackend())
    registry.register_snapshot("rated", {"mode": "joint", "remote_prefix": "rated",
                                         "estimated_elo": 1732.0}, is_anchor=True)
    monkeypatch.setattr(worker, "init_rl_params", lambda *_: SimpleNamespace(actor={}))
    monkeypatch.setattr(worker, "_download_actor_from_registry", lambda *_: Path("actor.msgpack"))
    monkeypatch.setattr(worker, "load_actor_weights", lambda *_: {})
    temperatures = []
    def evaluate(*_, **kwargs):
        assert kwargs["anchor_elos"] == {"rated": 1732.0}
        assert kwargs["anchor_masks"] == {}
        temperatures.append(kwargs.get("eval_temperature", 1.0))
        return {"per_anchor_win_rate": {"sparring_bot": 0.5}, "estimated_elo": 1620.0}
    monkeypatch.setattr(evaluator, "evaluate_vs_anchors", evaluate)
    report = worker._run_inline_league_eval(args, {}, net_config=None, env_config=default_config(),
                                           registry=registry, step_num=0, last_metrics={}, zero_nan_ok=True)
    assert temperatures == [1.0, 0.0]
    assert report["estimated_elo"] == 1620.0


def test_registry_namespace_and_local_delete(tmp_path):
    from kinetix.workers.hf_sync import LocalDirHubBackend
    from kinetix.workers.train_worker import _hub_path

    backend = LocalDirHubBackend(tmp_path)
    root = LeagueRegistryClient("test", backend=backend)
    a = LeagueRegistryClient("test", backend=backend, namespace="/training/a/")
    b = LeagueRegistryClient("test", backend=backend, namespace="training/b")
    a.register_snapshot("first", {"mode": "joint"})
    assert set(a.load_registry()[0]["snapshots"]) == {"first"}
    assert b.load_registry()[0]["snapshots"] == root.load_registry()[0]["snapshots"] == {}
    assert (tmp_path / "training/a/league_registry.json").is_file()
    assert _hub_path("/training/a/", "snapshots/x") == "training/a/snapshots/x"
    assert _hub_path("", "snapshots/x") == "snapshots/x"
    for _ in range(2):
        backend.commit_files("test", [FileCommitOp(a.registry_path, delete=True)],
                             commit_message="Delete test registry", parent_commit=backend.get_tip_sha("test"))
    assert not (tmp_path / a.registry_path).exists()


@pytest.mark.parametrize("actor_only,remote", [(False, False), (True, False), (False, True), (True, True)])
def test_init_checkpoint_preserves_fresh_optimizer(tmp_path, actor_only, remote):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from kinetix.rl.checkpoint import save_actor_weights, save_checkpoint
    from kinetix.rl.networks import RLParams
    from kinetix.rl.ppo import TrainState
    from kinetix.workers.train_worker import _try_resume_train_state

    source = tmp_path / "source"
    source_params = RLParams(actor={"w": jnp.array([3.0])}, critic={"w": jnp.array([4.0])})
    if actor_only:
        save_actor_weights(source / "actor.msgpack", source_params.actor)
    else:
        save_checkpoint(source, source_params, opt_state={"incompatible": jnp.array([1, 2])}, step=99)
    registry = LeagueRegistryClient(f"local://{tmp_path / 'hub'}", namespace="training") if remote else None
    init_path = str(source)
    if registry:
        registry.upload_artifact_bundle(source, "training/seed", commit_message="Upload seed")
        init_path = "hf:training/seed"
    args = parse_args(["--fresh", "--init-checkpoint", init_path, "--hf-prefix", "training", "--work-dir", str(tmp_path)])
    fresh = TrainState(params=RLParams(actor={"w": jnp.array([0.0])}, critic={"w": jnp.array([0.0])}),
                       opt_state=(jnp.array(0), {"moment": jnp.array([0.0])}), step=jnp.int32(0))
    loaded, _ = _try_resume_train_state(args, fresh, registry, tmp_path / "latest", "joint")
    assert int(loaded.step) == 0
    assert loaded.opt_state is fresh.opt_state
    np.testing.assert_array_equal(loaded.params.actor["w"], [3.0])
    np.testing.assert_array_equal(loaded.params.critic["w"], [0.0] if actor_only else [4.0])
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(loaded.params))
    args.fresh = False
    loaded, _ = _try_resume_train_state(args, fresh, registry, tmp_path / "latest", "joint")
    assert int(loaded.step) == 0
    assert loaded.opt_state is fresh.opt_state


def test_colab_environment_and_streaming(monkeypatch, capsys):
    import io

    script = colab_run.build_remote_script(env_vars={"KINETIX_COMPUTE_DTYPE": "bfloat16", "KINETIX_OPPONENT_REFRESH_INTERVAL": "32"})
    ast.parse(script)
    assert "os.environ.update({'KINETIX_COMPUTE_DTYPE': 'bfloat16'" in script
    class Process:
        stdout = io.StringIO("progress\nfinished\n")
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def wait(self):
            assert "progress" in capsys.readouterr().out
            return 0
    monkeypatch.setattr(colab_run.subprocess, "Popen", lambda *a, **kw: Process())
    result = colab_run._run_streaming(["colab", "run"])
    assert result.stdout == "progress\nfinished\n"
    assert result.returncode == 0


def test_subset_eval_wires_gates_replays_and_namespaced_report(tmp_path, monkeypatch):
    import jax.numpy as jnp
    from kinetix.rl import eval as evaluator
    from kinetix.rl.networks import RLParams
    from kinetix.workers import train_worker as worker

    args = parse_args(["--mode", "eval", "--eval-greedy", "--loadout-subset", "single", "--hf-prefix", "training",
                       "--work-dir", str(tmp_path), "--eval-max-ticks", "4"])
    registry = LeagueRegistryClient(f"local://{tmp_path / 'hub'}", namespace=args.hf_prefix)
    registry.register_snapshot("evaluated", {"mode": "joint"})
    def load_params(*_):
        args._eval_snapshot_id = "evaluated"
        return RLParams(actor={}, critic={})
    monkeypatch.setattr(worker, "_load_eval_params", load_params)
    monkeypatch.setattr(worker, "_load_specialist_anchors_from_registry", lambda *_: ({}, {}, {"rated": 1700.0}))
    monkeypatch.setattr(worker, "_device_summary", lambda *_: {})
    def round_robin(*_, **__):
        pytest.fail("Subset evaluation must skip full round robin")
    monkeypatch.setattr(evaluator, "evaluate_15x15_round_robin", round_robin)
    calls = []
    def gate(actor, cfg, masks, **kwargs):
        assert masks == (1, 2, 4, 8)
        calls.append(kwargs["temperature"])
        item = {"matches": 4, "win_rate": 0.5, "draw_rate": 0.25, "loss_rate": 0.25,
                "behavioral": {"air_z_max": 1.0, "sharp_flip_rate_10hz": 0.1}}
        return {"overall": item, "per_loadout": {str(m): item for m in masks}}
    monkeypatch.setattr(evaluator, "evaluate_loadout_gate", gate)
    def anchors(*_, **kwargs):
        assert kwargs["loadout_masks"] == (1, 2, 4, 8)
        assert kwargs["anchor_elos"] == {"rated": 1700.0}
        return {"estimated_elo": 1800.0 if kwargs.get("eval_temperature", 1.0) else 1900.0,
                "total_matches": 8}
    monkeypatch.setattr(evaluator, "evaluate_vs_anchors", anchors)
    def curate(params, specs, **kwargs):
        assert len(specs) == kwargs["top_k"] == 8
        for spec in specs:
            assert bool(jnp.all(jnp.sum(spec["element_masks"], axis=-1) == 1))
        assert sum("policy_fn" in s for s in specs) == 4
        assert sum("actor_params" in s for s in specs) == 4
        (kwargs["output_dir"] / "test.kxr").write_bytes(b"test")
        return []
    monkeypatch.setattr(evaluator, "curate_top_drama_replays", curate)
    assert worker._run_eval_mode(args, None, registry) == 0
    assert calls == [1.0, 0.0]
    report = json.loads((tmp_path / "eval_report.json").read_text())
    assert "loadout_gate_stochastic" in report and "loadout_gate_greedy" in report
    assert report["snapshot_id"] == "evaluated"
    assert registry.load_registry()[0]["snapshots"]["evaluated"]["estimated_elo"] == 1800.0
    assert (tmp_path / "hub/training/eval_reports/latest/eval_report.json").exists()
    assert list((tmp_path / "hub/training/replays").rglob("*.kxr"))


@pytest.mark.parametrize("stage,ticks", [("stage0", 600), ("stage1", 1200), ("stage2", 1800)])
def test_eval_tick_limit_defaults_to_curriculum(stage, ticks):
    from kinetix.sim.config import curriculum_env_config
    from kinetix.workers.train_worker import _resolve_eval_max_ticks

    cfg = curriculum_env_config(stage)
    args = parse_args(["--curriculum-stage", stage])
    assert args.eval_max_ticks is None
    assert _resolve_eval_max_ticks(args, cfg) == ticks
    args = parse_args(["--curriculum-stage", stage, "--eval-max-ticks", "42"])
    assert _resolve_eval_max_ticks(args, cfg) == 42


def test_curriculum_cli_and_strict_anchor_gate():
    from kinetix.workers.train_worker import _qualifies_as_anchor, _selected_sparring_bot
    from kinetix.rl.rollout import dummy_bot_action, sparring_bot_action

    defaults = parse_args([])
    assert defaults.curriculum_stage == "stage2"
    assert defaults.sparring_bot == "sparring"
    assert defaults.loadout_subset == "all"
    assert defaults.inverse_winrate_alpha == 0.3
    assert not defaults.eval_greedy
    assert _selected_sparring_bot(defaults) is sparring_bot_action
    args = parse_args(["--curriculum-stage", "stage0", "--sparring-bot", "dummy", "--loadout-subset", "single_dual", "--eval-greedy", "--inverse-winrate-alpha", "0.7"])
    assert args.curriculum_stage == "stage0"
    assert args.loadout_subset == "single_dual"
    assert args.eval_greedy
    assert args.inverse_winrate_alpha == 0.7
    assert _selected_sparring_bot(args) is dummy_bot_action
    assert not _qualifies_as_anchor(None)
    assert not _qualifies_as_anchor({"overall_win_rate": 1.0})
    assert not _qualifies_as_anchor({"vs_sparring_bot": 0.74999})
    assert _qualifies_as_anchor({"vs_sparring_bot": 0.75})


@pytest.mark.parametrize("subset,count", [("all", 15), ("single", 4), ("single_dual", 10)])
def test_loadout_subset_sampling(subset, count):
    import numpy as np
    from kinetix.rl.league import LeagueConfig, compute_loadout_sampling_probs, compute_opponent_loadout_probs

    probs = np.asarray(compute_loadout_sampling_probs(loadout_subset=subset))
    assert np.count_nonzero(probs) == count
    assert probs.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(probs, compute_opponent_loadout_probs(LeagueConfig(loadout_subset=subset)))


class TestLeagueRegistryCAS:
    def test_single_update_snapshot_and_eval_report(self) -> None:
        backend = InMemoryHubBackend()
        client = LeagueRegistryClient(REPO_ID, backend=backend)

        reg0, tip0 = client.load_registry()
        assert reg0["version"] == 1
        assert reg0["generation"] == 0
        assert reg0["snapshots"] == {}

        reg1 = client.register_snapshot(
            "joint_gen1",
            {"mode": "joint", "win_rate": 0.55},
            is_anchor=True,
        )
        assert reg1["generation"] == 1
        assert "joint_gen1" in reg1["snapshots"]
        assert "joint_gen1" in reg1["active_anchors"]
        assert reg1["active_exploiters"] == []

        reg2 = client.record_eval_report({"generation": 1, "mean_win_rate": 0.54})
        assert len(reg2["eval_history"]) == 1
        assert reg2["eval_history"][0]["mean_win_rate"] == 0.54

        tip_after = backend.get_tip_sha(REPO_ID)
        assert tip_after != tip0

    def test_stale_parent_commit_raises_cas_conflict(self) -> None:
        backend = InMemoryHubBackend()
        tip0 = backend.get_tip_sha(REPO_ID)
        tip1 = backend.commit_files(
            REPO_ID,
            [FileCommitOp(path_in_repo="a.txt", content=b"one")],
            commit_message="first",
            parent_commit=tip0,
        )
        assert tip1 != tip0
        with pytest.raises(CASConflictError):
            backend.commit_files(
                REPO_ID,
                [FileCommitOp(path_in_repo="b.txt", content=b"two")],
                commit_message="stale",
                parent_commit=tip0,
            )

    def test_cas_retry_preserves_concurrent_write(self) -> None:
        backend = InMemoryHubBackend()
        client_a = LeagueRegistryClient(REPO_ID, backend=backend)
        client_b = LeagueRegistryClient(REPO_ID, backend=backend)

        # Seed initial registry
        client_a.register_snapshot("seed_snap", {"mode": "joint"})

        injected_once = False
        orig_commit = backend.commit_files

        def racing_commit(repo_id, operations, *, commit_message, parent_commit, repo_type="model"):
            nonlocal injected_once
            if not injected_once and "worker_a" in commit_message:
                injected_once = True
                # Concurrent writer advances tip SHA between client_a's read and commit
                client_b.register_snapshot("snap_b", {"mode": "exploiter"}, is_exploiter=True)
            return orig_commit(
                repo_id,
                operations,
                commit_message=commit_message,
                parent_commit=parent_commit,
                repo_type=repo_type,
            )

        backend.commit_files = racing_commit  # type: ignore[method-assign]

        def _mutator_a(reg):
            reg["snapshots"]["snap_a"] = {"mode": "specialist", "specialist_mask": 3}
            reg["generation"] = reg.get("generation", 0) + 1
            return reg

        final_reg, _ = client_a.update_registry_cas(
            _mutator_a,
            commit_message="Update from worker_a",
            base_backoff_s=0.001,
        )

        assert injected_once is True
        assert "seed_snap" in final_reg["snapshots"]
        assert "snap_a" in final_reg["snapshots"]
        assert "snap_b" in final_reg["snapshots"]
        assert "snap_b" in final_reg["active_exploiters"]
        assert final_reg["generation"] == 3

    def test_multithreaded_concurrent_registrations(self) -> None:
        backend = InMemoryHubBackend()
        num_threads = 8

        def _worker(idx: int) -> None:
            client = LeagueRegistryClient(REPO_ID, backend=backend)
            client.register_snapshot(
                f"snap_{idx}",
                {"worker": idx, "mode": "specialist"},
                is_anchor=(idx % 2 == 0),
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = [pool.submit(_worker, i) for i in range(num_threads)]
            for fut in futures:
                fut.result()

        verifier = LeagueRegistryClient(REPO_ID, backend=backend)
        final_reg, _ = verifier.load_registry()
        assert final_reg["generation"] == num_threads
        assert len(final_reg["snapshots"]) == num_threads
        for i in range(num_threads):
            assert f"snap_{i}" in final_reg["snapshots"]

    def test_upload_artifact_bundle_and_delete_paths(self, tmp_path: Path) -> None:
        backend = InMemoryHubBackend()
        client = LeagueRegistryClient(REPO_ID, backend=backend)

        bundle_dir = tmp_path / "bundle"
        (bundle_dir / "nested").mkdir(parents=True)
        (bundle_dir / "actor.msgpack").write_bytes(b"actor-bytes")
        (bundle_dir / "nested" / "meta.json").write_text('{"ok": true}', encoding="utf-8")

        client.upload_artifact_bundle(
            bundle_dir,
            "smoke/run_123",
            commit_message="Upload smoke bundle",
        )
        assert backend.upload_folder_calls == 1
        assert backend.commit_calls == 1
        assert backend.read_file_bytes(REPO_ID, "smoke/run_123/actor.msgpack") == b"actor-bytes"
        assert (
            backend.read_file_bytes(REPO_ID, "smoke/run_123/nested/meta.json")
            == b'{"ok": true}'
        )

        downloaded = backend.download_file(
            REPO_ID, "smoke/run_123/actor.msgpack", tmp_path / "dl"
        )
        assert downloaded.read_bytes() == b"actor-bytes"

        client.delete_paths(
            ["smoke/run_123/actor.msgpack", "smoke/run_123/nested/meta.json"],
            commit_message="Cleanup smoke",
        )
        assert backend.read_file_bytes(REPO_ID, "smoke/run_123/actor.msgpack") is None
        assert backend.read_file_bytes(REPO_ID, "smoke/run_123/nested/meta.json") is None

    def test_hf_hub_backend_maps_412_to_cas_conflict(self) -> None:
        from huggingface_hub.errors import HfHubHTTPError

        backend = HfHubBackend(token="hf_test_dummy")
        mock_api = MagicMock()
        mock_resp = SimpleNamespace(status_code=412, text="Precondition Failed", headers={}, request=None)
        err = HfHubHTTPError("412 Client Error: Precondition Failed for parent_commit", response=mock_resp)
        mock_api.create_commit.side_effect = err
        backend._api = mock_api

        with pytest.raises(CASConflictError):
            backend.commit_files(
                REPO_ID,
                [FileCommitOp(path_in_repo="league_registry.json", content=b"{}")],
                commit_message="test",
                parent_commit="abc123",
            )


class TestKaggleTemplates:
    @pytest.mark.parametrize(
        ("rel_dir", "expected_slug", "expected_script", "is_tpu"),
        [
            (
                "kinetix/workers/kaggle_templates/tpu_v5e8",
                "miles2542/kinetix-tpu-v5e8-worker",
                "run_tpu_worker.py",
                True,
            ),
            (
                "kinetix/workers/kaggle_templates/gpu_t4",
                "miles2542/kinetix-gpu-t4-worker",
                "run_gpu_worker.py",
                False,
            ),
        ],
    )
    def test_kaggle_template_metadata_and_syntax(
        self,
        rel_dir: str,
        expected_slug: str,
        expected_script: str,
        is_tpu: bool,
    ) -> None:
        tpl_dir = REPO_ROOT / rel_dir
        meta = json.loads((tpl_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

        assert meta["id"] == expected_slug
        assert meta["code_file"] == expected_script
        assert meta["language"] == "python"
        assert meta["kernel_type"] == "script"
        assert meta["is_private"] == "true"
        assert meta["enable_internet"] == "true"

        if is_tpu:
            assert meta["enable_tpu"] == "true"
            assert meta["enable_gpu"] == "false"
            assert meta["machine_shape"] == "TpuV5E8"
        else:
            assert meta["enable_gpu"] == "true"
            assert meta["enable_tpu"] == "false"

        script_text = (tpl_dir / expected_script).read_text(encoding="utf-8")
        ast.parse(script_text)
        assert "UserSecretsClient" in script_text
        assert "HF_TOKEN" in script_text
        assert "kinetix.workers.train_worker" in script_text
        assert "constraints.txt" in script_text
        assert "_installed_jax_pins" in script_text
        assert "Preinstalled JAX version changed" in script_text
        assert "C:\\Users\\" not in script_text
        assert "git pull --ff-only" not in script_text
        assert '"git", "fetch"' in script_text
        assert "FETCH_HEAD" in script_text


class TestColabLauncher:
    def test_build_remote_script_has_try_finally_unassign_and_valid_syntax(self) -> None:
        script = colab_run.build_remote_script(
            mode="smoke",
            branch="main",
            hf_repo=REPO_ID,
            max_steps=5,
            wall_clock_minutes=20.0,
            extra_args=["--cleanup-smoke"],
        )
        ast.parse(script)
        assert "try:" in script
        assert "finally:" in script
        assert "from google.colab import runtime" in script
        assert "runtime.unassign()" in script
        assert "kinetix.workers.train_worker" in script
        assert "--cleanup-smoke" in script
        assert "constraints.txt" in script
        assert "_installed_jax_pins" in script
        assert "Preinstalled JAX version changed" in script
        assert "git pull --ff-only" not in script
        assert '"git", "fetch"' in script
        assert "FETCH_HEAD" in script

    def test_build_colab_command_and_dry_run_redacts_token(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cmd = colab_run.build_colab_command(
            "job.py",
            gpu="L4",
            high_mem=True,
            timeout=0,
            session_name="kinetix-test-session",
            env_vars={"HF_TOKEN": "hf_secret_123", "FOO": "bar"},
        )
        assert cmd[:4] == ["colab", "run", "--session", "kinetix-test-session"]
        assert "--gpu" in cmd and "L4" in cmd
        assert "--high-mem" in cmd
        assert "--timeout" in cmd and "0" in cmd
        assert "HF_TOKEN=hf_secret_123" in cmd

        monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token")
        rc = colab_run.main(["--gpu", "T4", "--mode", "smoke", "--dry-run"])
        assert rc == 0
        captured = capsys.readouterr()
        assert "--session kinetix-" in captured.out
        assert "hf_super_secret_token" not in captured.out
        assert "HF_TOKEN=***" in captured.out

    def test_cleanup_leaked_sessions_is_scoped_to_session_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(list(cmd))
            if cmd == ["colab", "sessions"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout="kinetix-other-999\nkinetix-mine-123\n",
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(colab_run.subprocess, "run", fake_run)
        colab_run._cleanup_leaked_sessions("kinetix-mine-123")
        assert calls == [
            ["colab", "sessions"],
            ["colab", "stop", "-s", "kinetix-mine-123"],
        ]

        calls.clear()
        colab_run._cleanup_leaked_sessions("kinetix-not-present")
        assert calls == [["colab", "sessions"]]

    def test_build_colab_command_rejects_gpu_and_tpu_together(self) -> None:
        with pytest.raises(ValueError, match="Cannot specify both"):
            colab_run.build_colab_command("job.py", gpu="T4", tpu="V5E1")


class TestTrainWorkerCLI:
    def test_cli_defaults_and_all_modes(self) -> None:
        default_args = parse_args([])
        assert default_args.mode == "smoke"
        assert default_args.wall_clock_minutes == 30.0
        assert default_args.balance_mode == "competitive"
        assert default_args.specialist_mask == 1
        assert default_args.pool_size == 16
        assert default_args.envs_per_device == 64
        assert default_args.rollout_len == 64
        assert default_args.seed == 42
        assert default_args.cleanup_smoke is False
        assert default_args.max_env_steps is None
        assert default_args.pool_snapshot_interval_steps == 150
        assert default_args.snapshot_id is None
        assert default_args.register_as_anchor is False
        assert default_args.eval_interval_steps == 0
        assert default_args.run_final_eval is False
        assert default_args.eval_mode == "joint"

        for mode in ("specialist", "joint", "exploiter", "eval", "smoke"):
            parsed = parse_args(["--mode", mode, "--balance-mode", "unbound_avatar", "--specialist-mask", "15"])
            assert parsed.mode == mode
            assert parsed.balance_mode == "unbound_avatar"
            assert parsed.specialist_mask == 15

    def test_cli_rejects_invalid_specialist_mask(self) -> None:
        with pytest.raises(SystemExit):
            parse_args(["--specialist-mask", "0"])
        with pytest.raises(SystemExit):
            parse_args(["--specialist-mask", "16"])

    def test_compute_deadline_safety_margin(self) -> None:
        deadline, margin = compute_deadline(30.0, start_monotonic=1000.0)
        assert margin == pytest.approx(3.0)
        assert deadline == pytest.approx(1000.0 + 27.0 * 60.0)

        deadline_long, margin_long = compute_deadline(480.0, start_monotonic=1000.0)
        assert margin_long == pytest.approx(5.0)
        assert deadline_long == pytest.approx(1000.0 + 475.0 * 60.0)


def _extract_json_events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            events.append(json.loads(line))
    return events


class TestTrainWorkerEndToEnd:
    def test_smoke_mode_end_to_end(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from kinetix.workers import train_worker

        work_dir = tmp_path / "smoke_work"
        rc = train_worker.main(
            [
                "--mode",
                "smoke",
                "--max-steps",
                "2",
                "--pool-size",
                "2",
                "--envs-per-device",
                "4",
                "--rollout-len",
                "8",
                "--work-dir",
                str(work_dir),
            ]
        )
        assert rc == 0
        events = _extract_json_events(capsys.readouterr().out)
        summary = [e for e in events if e.get("event") == "worker_summary"][-1]
        assert summary["mode"] == "smoke"
        assert summary["zero_nan_ok"] is True
        assert summary["steps_done"] == 2

    def test_joint_mode_saves_and_resumes_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from kinetix.workers import train_worker

        work_dir = tmp_path / "joint_work"
        argv = [
            "--mode",
            "joint",
            "--max-steps",
            "1",
            "--pool-size",
            "2",
            "--envs-per-device",
            "4",
            "--rollout-len",
            "8",
            "--work-dir",
            str(work_dir),
        ]
        rc1 = train_worker.main(argv)
        assert rc1 == 0
        events1 = _extract_json_events(capsys.readouterr().out)
        summary1 = [e for e in events1 if e.get("event") == "worker_summary"][-1]
        assert summary1["zero_nan_ok"] is True
        step1 = summary1["optimizer_step"]
        assert step1 > 0
        assert (work_dir / "checkpoints" / "latest" / "joint" / "params.msgpack").exists()

        rc2 = train_worker.main(argv)
        assert rc2 == 0
        events2 = _extract_json_events(capsys.readouterr().out)
        summary2 = [e for e in events2 if e.get("event") == "worker_summary"][-1]
        assert summary2["zero_nan_ok"] is True
        assert summary2["optimizer_step"] == 2 * step1

    def test_eval_mode_writes_report_and_kxr_replays(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from kinetix.workers import train_worker

        work_dir = tmp_path / "eval_work"
        rc = train_worker.main(
            [
                "--mode",
                "eval",
                "--eval-matches-per-pair",
                "1",
                "--eval-max-ticks",
                "10",
                "--eval-greedy",
                "--work-dir",
                str(work_dir),
            ]
        )
        assert rc == 0
        events = _extract_json_events(capsys.readouterr().out)
        summary = [e for e in events if e.get("event") == "worker_summary"][-1]
        assert summary["mode"] == "eval"
        assert summary["curated_count"] == 5
        assert (work_dir / "eval_report.json").exists()
        eval_report = json.loads((work_dir / "eval_report.json").read_text(encoding="utf-8"))
        assert "anchor_eval" in eval_report
        assert "dummy_bot" in eval_report["anchor_eval"]["per_anchor_win_rate"]
        assert "sparring_bot" in eval_report["anchor_eval"]["per_anchor_win_rate"]
        assert "greedy" in eval_report
        assert "hit_rate" in eval_report["greedy"]["behavioral"]
        kxr_files = list((work_dir / "curated_replays").glob("*.kxr"))
        assert len(kxr_files) == 5

    def test_specialist_anchor_max_env_steps_eval_and_eval_mode_selection(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import jax
        import numpy as np

        from kinetix.rl.networks import NetworkConfig, init_rl_params
        from kinetix.workers import train_worker

        backend = InMemoryHubBackend()
        registry = LeagueRegistryClient(REPO_ID, backend=backend)

        # 1. Train joint checkpoint first (creates joint snapshot with trained critic)
        joint_dir = tmp_path / "joint_work"
        rc_j = train_worker.main(
            [
                "--mode",
                "joint",
                "--max-env-steps",
                "16",
                "--envs-per-device",
                "4",
                "--rollout-len",
                "4",
                "--pool-size",
                "2",
                "--pool-snapshot-interval-steps",
                "1",
                "--snapshot-id",
                "joint_anchor_1",
                "--work-dir",
                str(joint_dir),
            ]
        )
        assert rc_j == 0
        events_j = _extract_json_events(capsys.readouterr().out)
        summary_j = [e for e in events_j if e.get("event") == "worker_summary"][-1]
        assert summary_j["steps_done"] == 1
        assert summary_j["snapshot_id"] == "joint_anchor_1"
        assert (joint_dir / "snapshots" / "joint_anchor_1" / "params.msgpack").exists()
        assert (joint_dir / "snapshots" / "joint_anchor_1" / "actor.msgpack").exists()

        # Upload joint snapshot to InMemoryHubBackend
        registry.upload_artifact_bundle(
            joint_dir / "snapshots" / "joint_anchor_1",
            "snapshots/joint_anchor_1",
            commit_message="Upload joint_anchor_1",
        )
        registry.register_snapshot(
            "joint_anchor_1",
            {
                "mode": "joint",
                "step": summary_j["optimizer_step"],
                "remote_prefix": "snapshots/joint_anchor_1",
                "is_anchor": True,
            },
            is_anchor=True,
        )

        # 2. Train specialist snapshot after joint (newer generation) with --run-final-eval
        spec_dir = tmp_path / "spec_work"
        rc_s = train_worker.main(
            [
                "--mode",
                "specialist",
                "--specialist-mask",
                "1",
                "--max-steps",
                "1",
                "--envs-per-device",
                "4",
                "--rollout-len",
                "4",
                "--pool-size",
                "2",
                "--snapshot-id",
                "specialist_fire",
                "--register-as-anchor",
                "--run-final-eval",
                "--eval-max-ticks",
                "10",
                "--seed",
                "7",
                "--work-dir",
                str(spec_dir),
            ]
        )
        assert rc_s == 0
        assert (spec_dir / "specialist_eval.json").exists()
        assert (spec_dir / "snapshots" / "specialist_fire" / "specialist_eval.json").exists()
        assert (spec_dir / "snapshots" / "specialist_fire" / "params.msgpack").exists()
        spec_eval = json.loads((spec_dir / "specialist_eval.json").read_text(encoding="utf-8"))
        assert spec_eval["specialist_mask"] == 1
        assert spec_eval["total_matches"] == 64

        registry.upload_artifact_bundle(
            spec_dir / "snapshots" / "specialist_fire",
            "snapshots/specialist_fire",
            commit_message="Upload specialist_fire",
        )
        registry.register_snapshot(
            "specialist_fire",
            {
                "mode": "specialist",
                "specialist_mask": 1,
                "step": 1,
                "remote_prefix": "snapshots/specialist_fire",
                "is_anchor": True,
            },
            is_anchor=True,
        )

        # 3. Verify _load_eval_params with --eval-mode joint selects joint_anchor_1 (not newer specialist_fire)
        #    and loads its critic params (differs from fresh template critic)
        net_cfg = NetworkConfig(compute_dtype="float32")
        eval_args = parse_args(
            [
                "--mode",
                "eval",
                "--eval-mode",
                "joint",
                "--seed",
                "999",
                "--work-dir",
                str(tmp_path / "eval_cache_work"),
            ]
        )
        loaded_joint = train_worker._load_eval_params(eval_args, net_cfg, registry)
        fresh_template = init_rl_params(jax.random.PRNGKey(999), net_cfg)
        critic_diffs = [
            not np.allclose(np.asarray(a), np.asarray(b))
            for a, b in zip(
                jax.tree.leaves(loaded_joint.critic),
                jax.tree.leaves(fresh_template.critic),
                strict=True,
            )
        ]
        assert any(critic_diffs), "Critic params should be loaded from params.msgpack, not fresh template"

        # Verify explicit --snapshot-id selects specialist_fire
        spec_eval_args = parse_args(
            [
                "--mode",
                "eval",
                "--snapshot-id",
                "specialist_fire",
                "--seed",
                "999",
                "--work-dir",
                str(tmp_path / "eval_cache_work2"),
            ]
        )
        loaded_spec = train_worker._load_eval_params(spec_eval_args, net_cfg, registry)
        actor_diffs = [
            not np.allclose(np.asarray(a), np.asarray(b))
            for a, b in zip(
                jax.tree.leaves(loaded_spec.actor),
                jax.tree.leaves(loaded_joint.actor),
                strict=True,
            )
        ]
        assert any(actor_diffs)

    def test_tree_all_finite_scalar_and_compute_dtype(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import jax.numpy as jnp

        from kinetix.workers.train_worker import _tree_all_finite, resolve_compute_dtype

        assert _tree_all_finite({"a": jnp.ones((2, 3)), "b": jnp.zeros((4,))}) is True
        assert _tree_all_finite({"a": jnp.array([1.0, jnp.nan])}) is False
        assert _tree_all_finite({"a": jnp.array([1.0, jnp.inf])}) is False

        assert resolve_compute_dtype("float32") == "float32"
        assert resolve_compute_dtype("bfloat16") == "bfloat16"
        assert resolve_compute_dtype("float16") == "float16"
        monkeypatch.setattr("jax.default_backend", lambda: "tpu")
        assert resolve_compute_dtype("auto") == "bfloat16"
        monkeypatch.setattr("jax.default_backend", lambda: "gpu")
        assert resolve_compute_dtype("auto") == "float16"
        monkeypatch.setattr("jax.default_backend", lambda: "cpu")
        assert resolve_compute_dtype("auto") == "float32"
        with pytest.raises(ValueError, match="KINETIX_COMPUTE_DTYPE"):
            resolve_compute_dtype("int8")

    def test_run_league_train_block_switch_and_param_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numpy as np

        from kinetix.rl import league as league_mod
        from kinetix.workers import train_worker

        calls = {"alloc": 0, "gather": 0}
        alloc_plan = [
            (np.array([0, 0], dtype=np.int32), np.array([True, False], dtype=bool)),
            (np.array([0, 0], dtype=np.int32), np.array([True, False], dtype=bool)),
            (np.array([1, 0], dtype=np.int32), np.array([False, False], dtype=bool)),
        ]

        def fake_alloc(pool, cfg, rng=None):
            idx = min(calls["alloc"], len(alloc_plan) - 1)
            calls["alloc"] += 1
            return alloc_plan[idx]

        orig_gather = league_mod.gather_block_opponent_params

        def counting_gather(pool_actor_params, block_slot_indices):
            calls["gather"] += 1
            return orig_gather(pool_actor_params, block_slot_indices)

        monkeypatch.setattr(league_mod, "allocate_opponent_blocks", fake_alloc)
        monkeypatch.setattr(league_mod, "gather_block_opponent_params", counting_gather)
        monkeypatch.setenv("KINETIX_OPPONENT_REFRESH_INTERVAL", "1")
        monkeypatch.setenv("KINETIX_ACTIVE_BLOCKS", "2")

        work_dir = tmp_path / "league_cache_work"
        rc = train_worker.main(
            [
                "--mode",
                "joint",
                "--max-steps",
                "3",
                "--envs-per-device",
                "4",
                "--pool-size",
                "2",
                "--rollout-len",
                "2",
                "--work-dir",
                str(work_dir),
            ]
        )
        assert rc == 0
        assert calls["alloc"] == 3
        # Step 0 gathers, Step 1 hits cache, Step 2 switches block and gathers again
        assert calls["gather"] == 2

    def test_runtime_hyperparams_hardware_defaults_and_env_overrides(self, monkeypatch) -> None:
        from kinetix.workers import train_worker

        args_joint = parse_args(["--mode", "joint"])
        assert train_worker._resolve_runtime_hyperparams(args_joint, is_smoke=False, backend="tpu") == (512, 64, 2, 4, 4)
        assert train_worker._resolve_runtime_hyperparams(args_joint, is_smoke=False, backend="gpu") == (256, 64, 2, 4, 4)
        assert train_worker._resolve_runtime_hyperparams(args_joint, is_smoke=False, backend="cpu") == (64, 32, 4, 4, 4)

        args_exp = parse_args(["--mode", "exploiter"])
        assert train_worker._resolve_runtime_hyperparams(args_exp, is_smoke=False, backend="tpu") == (512, 64, 2, 4, 1)

        monkeypatch.setenv("KINETIX_ENVS_PER_DEVICE", "128")
        monkeypatch.setenv("KINETIX_ROLLOUT_LEN", "24")
        monkeypatch.setenv("KINETIX_NUM_EPOCHS", "3")
        monkeypatch.setenv("KINETIX_NUM_MINIBATCHES", "8")
        monkeypatch.setenv("KINETIX_ACTIVE_BLOCKS", "2")
        assert train_worker._resolve_runtime_hyperparams(args_joint, is_smoke=False, backend="tpu") == (128, 24, 3, 8, 2)
        assert train_worker._resolve_runtime_hyperparams(args_joint, is_smoke=True, backend="cpu") == (128, 24, 3, 8, 2)

