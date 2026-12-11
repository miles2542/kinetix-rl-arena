"""Unified stateless training and evaluation worker CLI for Kinetix RL Arena."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from kinetix.rl.checkpoint import (
    _cast_to_target_dtypes,
    configure_jax_fp32,
    load_actor_weights,
    load_checkpoint,
    save_actor_weights,
    save_checkpoint,
)
from kinetix.rl.networks import NetworkConfig, RLParams, init_rl_params
from kinetix.rl.ppo import (
    PPOConfig,
    TrainState,
    create_device_mesh,
    create_train_state,
    make_sharded_train_step,
    replicate_pytree,
    shard_rollout_carry,
)
from kinetix.rl.rollout import RolloutCarry, dummy_bot_action, sparring_bot_action, init_rollout_carry
from kinetix.sim.config import EnvConfig, curriculum_env_config
from kinetix.workers.hf_sync import LeagueRegistryClient

VALID_MODES = ("specialist", "joint", "exploiter", "eval", "smoke")
VALID_BALANCE_MODES = ("competitive", "unbound_avatar")


def _hub_path(prefix: str, rel: str) -> str:
    prefix = prefix.strip("/")
    return f"{prefix}/{rel}" if prefix else rel


def _active_loadout_masks(args: argparse.Namespace) -> tuple[int, ...]:
    return {"single": (1, 2, 4, 8), "single_dual": (1, 2, 4, 8, 3, 5, 6, 9, 10, 12),
            "all": tuple(range(1, 16))}[args.loadout_subset]


def _specialist_mask_type(value: str) -> int:
    ival = int(value)
    if not 1 <= ival <= 15:
        raise argparse.ArgumentTypeError(
            f"--specialist-mask must be in 1..15, got {value}"
        )
    return ival


class _TrackExplicitIntAction(argparse.Action):
    """Store integer CLI value and mark it as explicitly provided."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, int(values))
        setattr(namespace, f"_explicit_{self.dest}", True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kinetix.workers.train_worker",
        description="Stateless Kinetix RL Arena training/evaluation worker.",
    )
    parser.add_argument("--curriculum-stage", choices=("stage0", "stage1", "stage2"), default="stage2")
    parser.add_argument("--sparring-bot", choices=("dummy", "sparring"), default="sparring")
    parser.add_argument("--loadout-subset", choices=("all", "single", "single_dual"), default="all")
    parser.add_argument("--eval-greedy", action="store_true")
    parser.add_argument("--exploiter-target", type=str, default=None)
    parser.add_argument("--inverse-winrate-alpha", type=float, default=0.3)
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="smoke",
        help="Worker execution mode.",
    )
    parser.add_argument(
        "--wall-clock-minutes",
        type=float,
        default=30.0,
        help="Total wall-clock budget in minutes (exits with safety margin before limit).",
    )
    parser.add_argument("--hf-prefix", default="", help="Hub namespace for registry and output artifacts.")
    parser.add_argument("--init-checkpoint", default=None,
                        help="Initialize fresh weights from a local directory or hf:<exact Hub subpath>.")
    parser.add_argument("--export-gate-replays", action="store_true",
                        help="Export sparring and self-play replays across the active loadout subset.")
    parser.add_argument("--full-round-robin", action="store_true",
                        help="Run the full 15x15 tournament even with a restricted loadout subset.")
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face Hub repo_id (e.g. miles2542/kinetix-rl-arena-artifacts).",
    )
    parser.add_argument(
        "--checkpoint-interval-mins",
        type=float,
        default=15.0,
        help="Checkpoint and snapshot sync interval in minutes.",
    )
    parser.add_argument(
        "--balance-mode",
        choices=VALID_BALANCE_MODES,
        default="competitive",
        help="Simulator balance mode.",
    )
    parser.add_argument(
        "--specialist-mask",
        type=_specialist_mask_type,
        default=1,
        help="Element loadout bitmask (1..15) for specialist mode.",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=16,
        help="League opponent pool capacity.",
    )
    parser.add_argument(
        "--envs-per-device",
        type=int,
        action=_TrackExplicitIntAction,
        default=64,
        help="Number of vectorized environments per accelerator device.",
    )
    parser.add_argument(
        "--rollout-len",
        type=int,
        action=_TrackExplicitIntAction,
        default=64,
        help="Rollout horizon length per PPO update.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on PPO update steps (useful for smoke tests).",
    )
    parser.add_argument(
        "--max-env-steps",
        type=int,
        default=None,
        help="Optional cap on total environment steps across all devices.",
    )
    parser.add_argument(
        "--pool-snapshot-interval-steps",
        type=int,
        default=150,
        help="Insert learner actor snapshot into LeaguePool every N PPO updates (0 disables).",
    )
    parser.add_argument(
        "--bc-warmstart-steps",
        type=int,
        default=0,
        help="Optional behavioral cloning warm-start steps against the selected scripted opponent on fresh runs.",
    )
    parser.add_argument(
        "--dummy-ppo-steps",
        type=int,
        default=0,
        help="Optional PPO bootstrap updates against the selected scripted opponent on fresh runs before league self-play.",
    )
    parser.add_argument(
        "--dummy-mix-interval",
        type=int,
        default=0,
        help="Run 1 PPO update against the selected scripted opponent every N league updates to prevent self-play forgetting (0 disables).",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.001,
        help="PPO entropy bonus coefficient (default 0.001 for 4-head factored action space).",
    )
    parser.add_argument(
        "--lr-end-factor",
        type=float,
        default=1.0,
        help="Cosine LR decay final multiplier (e.g. 0.1 decays 3e-4 -> 3e-5 over --max-env-steps; 1.0 = constant).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from scratch without resuming an existing checkpoint from HF Hub or local work_dir.",
    )
    parser.add_argument(
        "--snapshot-id",
        type=str,
        default=None,
        help="Optional explicit snapshot ID for registration or evaluation.",
    )
    parser.add_argument(
        "--register-as-anchor",
        action="store_true",
        help="Register the final snapshot as a frozen anchor in league_registry.json.",
    )
    parser.add_argument(
        "--eval-interval-steps",
        type=int,
        default=0,
        help="Run periodic inline evaluation every N PPO updates (0 disables).",
    )
    parser.add_argument(
        "--run-final-eval",
        action="store_true",
        help="Run final anchor/behavioral evaluation at the end of training.",
    )
    parser.add_argument(
        "--eval-mode",
        choices=("joint", "specialist", "exploiter", "any"),
        default="joint",
        help="Snapshot mode filter when auto-selecting from league_registry.json in eval mode.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("./work_kinetix"),
        help="Local working directory for checkpoints and temporary artifacts.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional checkpoint or snapshot directory for eval/resume.",
    )
    parser.add_argument(
        "--eval-matches-per-pair",
        type=int,
        default=2,
        help="Matches per ordered 15x15 pair in eval mode.",
    )
    parser.add_argument(
        "--eval-max-ticks",
        type=int,
        default=None,
        help="Maximum match ticks in eval mode (defaults to the curriculum stage limit).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PRNG seed.",
    )
    parser.add_argument(
        "--cleanup-smoke",
        action="store_true",
        help="In smoke mode with --hf-repo, delete throwaway smoke artifacts after verification.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def _resolve_eval_max_ticks(args: argparse.Namespace, env_config: EnvConfig) -> int:
    return int(env_config.max_ticks) if args.eval_max_ticks is None else args.eval_max_ticks


def compute_deadline(
    wall_clock_minutes: float,
    start_monotonic: float | None = None,
) -> tuple[float, float]:
    """Return (deadline_monotonic_s, safety_margin_minutes)."""
    now = time.monotonic() if start_monotonic is None else start_monotonic
    safety_margin_min = min(5.0, 0.1 * max(0.0, wall_clock_minutes))
    budget_min = max(0.0, wall_clock_minutes - safety_margin_min)
    return now + budget_min * 60.0, safety_margin_min


def _emit_json(event: str, **payload: Any) -> None:
    record = {"event": event, **payload}
    print(json.dumps(record, sort_keys=True), flush=True)


@jax.jit
def _all_finite_scalar(tree: Any) -> jnp.ndarray:
    return jax.tree_util.tree_reduce(
        lambda acc, x: acc & jnp.all(jnp.isfinite(x)),
        tree,
        jnp.bool_(True),
    )


def _tree_all_finite(tree: Any) -> bool:
    return bool(_all_finite_scalar(tree))


def resolve_compute_dtype(spec: str | None = None) -> str:
    """Resolve KINETIX_COMPUTE_DTYPE ('auto', 'float32', 'bfloat16', 'float16')."""
    raw = os.environ.get("KINETIX_COMPUTE_DTYPE", "auto") if spec is None else spec
    norm = raw.strip().lower()
    if norm == "auto":
        backend = jax.default_backend().lower()
        if backend == "tpu":
            return "bfloat16"
        if backend in ("gpu", "cuda"):
            return "float16"
        return "float32"
    if norm in ("float32", "bfloat16", "float16"):
        return norm
    raise ValueError(
        f"Unsupported KINETIX_COMPUTE_DTYPE {raw!r}; "
        "expected 'auto', 'float32', 'bfloat16', or 'float16'"
    )


def _resolve_balance_mode(balance_mode: str) -> int:
    return 0 if balance_mode == "competitive" else 1


def _device_summary(mesh: Any) -> dict[str, Any]:
    devices = list(mesh.devices.flat)
    return {
        "platform": devices[0].platform if devices else "unknown",
        "device_count": len(devices),
        "devices": [f"{d.platform}:{d.id}" for d in devices],
    }


def _init_sharded_carry(
    rng_key: jnp.ndarray,
    num_devices: int,
    envs_per_device: int,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    mesh: Any,
    use_team_symmetry: bool = True,
    loadout_probs: jnp.ndarray | None = None,
) -> RolloutCarry:
    keys = jax.random.split(rng_key, num_devices)
    carries = [
        init_rollout_carry(
            keys[d],
            envs_per_device,
            net_config=net_config,
            env_config=env_config,
            use_team_symmetry=use_team_symmetry,
            loadout_probs=loadout_probs,
        )
        for d in range(num_devices)
    ]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *carries)
    return shard_rollout_carry(stacked, mesh)


def _resolve_num_minibatches(envs_per_device: int, desired: int = 4) -> int:
    if envs_per_device % desired == 0:
        return desired
    if envs_per_device % 2 == 0:
        return 2
    return 1


def _resolve_runtime_hyperparams(
    args: argparse.Namespace,
    *,
    is_smoke: bool,
    backend: str | None = None,
) -> tuple[int, int, int, int, int]:
    """Resolve (envs_per_dev, rollout_len, num_epochs, num_minibatches, active_blocks)."""
    be = jax.default_backend() if backend is None else backend
    if is_smoke:
        hw_envs, hw_rollout, hw_epochs, hw_mb = 64, 32, 1, 2
    elif be == "tpu":
        hw_envs, hw_rollout, hw_epochs, hw_mb = 512, 64, 2, 4
    elif be == "gpu":
        hw_envs, hw_rollout, hw_epochs, hw_mb = 256, 64, 2, 4
    else:
        hw_envs, hw_rollout, hw_epochs, hw_mb = 64, 32, 4, 4

    env_envs = os.environ.get("KINETIX_ENVS_PER_DEVICE", "").strip()
    if env_envs:
        envs_per_dev = int(env_envs)
    elif getattr(args, "_explicit_envs_per_device", False):
        envs_per_dev = int(args.envs_per_device)
    else:
        envs_per_dev = hw_envs

    env_rollout = os.environ.get("KINETIX_ROLLOUT_LEN", "").strip()
    if env_rollout:
        rollout_len = int(env_rollout)
    elif getattr(args, "_explicit_rollout_len", False):
        rollout_len = min(int(args.rollout_len), 16) if is_smoke else int(args.rollout_len)
    else:
        rollout_len = hw_rollout

    env_epochs = os.environ.get("KINETIX_NUM_EPOCHS", "").strip()
    num_epochs = int(env_epochs) if env_epochs else hw_epochs

    env_mb = os.environ.get("KINETIX_NUM_MINIBATCHES", "").strip()
    num_minibatches = int(env_mb) if env_mb else _resolve_num_minibatches(envs_per_dev, desired=hw_mb)

    env_ab = os.environ.get("KINETIX_ACTIVE_BLOCKS", "").strip()
    if env_ab:
        active_blocks = int(env_ab)
    else:
        default_ab = 1 if args.mode == "exploiter" else 4
        active_blocks = default_ab if envs_per_dev >= default_ab else max(1, envs_per_dev)

    return envs_per_dev, rollout_len, num_epochs, num_minibatches, active_blocks


def _validate_league_shapes(
    envs_per_device: int,
    pool_size: int,
    active_blocks: int,
    num_minibatches: int,
) -> None:
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}")
    if active_blocks < 1:
        raise ValueError(f"active_blocks must be >= 1, got {active_blocks}")
    if envs_per_device % active_blocks != 0:
        raise ValueError(
            f"envs_per_device ({envs_per_device}) must be divisible by active_blocks ({active_blocks})"
        )
    if envs_per_device % num_minibatches != 0:
        raise ValueError(
            f"envs_per_device ({envs_per_device}) must be divisible by num_minibatches ({num_minibatches})"
        )


def _mode_key(mode: str, specialist_mask: int) -> str:
    return f"{mode}_m{specialist_mask}" if mode == "specialist" else mode


def _sorted_snapshot_items(reg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    snapshots = reg.get("snapshots", {})
    if not isinstance(snapshots, dict):
        return []
    return sorted(
        ((str(k), dict(v)) for k, v in snapshots.items() if isinstance(v, dict)),
        key=lambda item: (int(item[1].get("generation", 0)), int(item[1].get("step", 0)), item[0]),
    )


def _download_checkpoint_from_registry(
    registry: LeagueRegistryClient,
    remote_prefix: str,
    dest_dir: Path,
) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    prefix = remote_prefix.strip("/")
    for fname in ("meta.json", "params.msgpack", "opt_state.msgpack"):
        try:
            registry.backend.download_file(
                registry.repo_id,
                f"{prefix}/{fname}",
                dest_dir,
                repo_type=registry.repo_type,
            )
            src = dest_dir / prefix / fname
            if src.exists() and src != dest_dir / fname:
                (dest_dir / fname).write_bytes(src.read_bytes())
        except Exception:
            if fname != "opt_state.msgpack":
                return False
    return (dest_dir / "meta.json").exists() and (dest_dir / "params.msgpack").exists()


def _download_actor_from_registry(
    registry: LeagueRegistryClient,
    remote_prefix: str,
    dest_dir: Path,
) -> Path | None:
    prefix = remote_prefix.strip("/")
    try:
        downloaded = registry.backend.download_file(
            registry.repo_id,
            f"{prefix}/actor.msgpack",
            dest_dir,
            repo_type=registry.repo_type,
        )
        return downloaded if downloaded.exists() else None
    except Exception:
        return None


def _try_resume_train_state(
    args: argparse.Namespace,
    train_state: TrainState,
    registry: LeagueRegistryClient | None,
    local_latest_dir: Path,
    mode_key: str,
) -> tuple[TrainState, dict[str, Any] | None]:
    init_checkpoint = getattr(args, "init_checkpoint", None)
    explicit_resume = args.checkpoint_dir is not None and (args.checkpoint_dir / "params.msgpack").exists()
    if getattr(args, "fresh", False) or (init_checkpoint and not explicit_resume):
        if init_checkpoint:
            if init_checkpoint.startswith("hf:"):
                if registry is None:
                    raise ValueError("hf: initialization requires --hf-repo")
                remote = init_checkpoint[3:].strip("/")
                init_dir = args.work_dir / "init_checkpoint"
                if not _download_checkpoint_from_registry(registry, remote, init_dir):
                    actor_path = _download_actor_from_registry(registry, remote, init_dir)
                    if actor_path is None:
                        raise FileNotFoundError(f"No initialization weights at {remote}")
                    params = RLParams(actor=load_actor_weights(actor_path, train_state.params.actor), critic=train_state.params.critic)
                else:
                    params = load_checkpoint(init_dir, train_state.params).params
            else:
                params = _load_params_from_local_dir(Path(init_checkpoint), train_state.params)
                if params is None:
                    raise FileNotFoundError(f"No initialization weights at {init_checkpoint}")
            train_state = TrainState(params=params, opt_state=train_state.opt_state, step=jnp.int32(0))
        return train_state, registry.load_registry()[0] if registry is not None else None
    if args.checkpoint_dir is not None and (args.checkpoint_dir / "params.msgpack").exists():
        ckpt = load_checkpoint(
            args.checkpoint_dir,
            train_state.params,
            target_opt_state=train_state.opt_state,
        )
        restored = TrainState(
            params=ckpt.params,
            opt_state=ckpt.opt_state if ckpt.opt_state is not None else train_state.opt_state,
            step=jnp.int32(ckpt.step),
        )
        reg = registry.load_registry()[0] if registry is not None else None
        return restored, reg

    if (local_latest_dir / "meta.json").exists() and (local_latest_dir / "params.msgpack").exists():
        ckpt = load_checkpoint(
            local_latest_dir,
            train_state.params,
            target_opt_state=train_state.opt_state,
        )
        restored = TrainState(
            params=ckpt.params,
            opt_state=ckpt.opt_state if ckpt.opt_state is not None else train_state.opt_state,
            step=jnp.int32(ckpt.step),
        )
        reg = registry.load_registry()[0] if registry is not None else None
        return restored, reg

    if registry is None:
        return train_state, None

    reg, _ = registry.load_registry()
    if _download_checkpoint_from_registry(registry, _hub_path(args.hf_prefix, f"checkpoints/latest/{mode_key}"), local_latest_dir):
        ckpt = load_checkpoint(
            local_latest_dir,
            train_state.params,
            target_opt_state=train_state.opt_state,
        )
        restored = TrainState(
            params=ckpt.params,
            opt_state=ckpt.opt_state if ckpt.opt_state is not None else train_state.opt_state,
            step=jnp.int32(ckpt.step),
        )
        return restored, reg

    for _snap_id, meta in reversed(_sorted_snapshot_items(reg)):
        if meta.get("mode") != args.mode:
            continue
        if args.mode == "specialist" and int(meta.get("specialist_mask", -1)) != args.specialist_mask:
            continue
        remote_prefix = str(meta.get("remote_prefix", "")).strip("/")
        if not remote_prefix:
            continue
        if _download_checkpoint_from_registry(registry, f"{remote_prefix}/checkpoint", local_latest_dir):
            ckpt = load_checkpoint(
                local_latest_dir,
                train_state.params,
                target_opt_state=train_state.opt_state,
            )
            restored = TrainState(
                params=ckpt.params,
                opt_state=ckpt.opt_state if ckpt.opt_state is not None else train_state.opt_state,
                step=jnp.int32(ckpt.step),
            )
            return restored, reg

    return train_state, reg


def _build_league_pool(
    args: argparse.Namespace,
    initial_actor_params: Any,
    registry: LeagueRegistryClient | None,
    reg_data: dict[str, Any] | None,
):
    from kinetix.rl.league import (
        SLOT_ROLE_EXPLOITER,
        SLOT_ROLE_PFSP,
        LeaguePool,
        init_league_pool,
        stack_actor_params,
    )

    pool_size = args.pool_size
    target = args.exploiter_target if args.mode == "exploiter" else None
    if target is not None and (registry is None or reg_data is None or target not in reg_data.get("snapshots", {})):
        raise ValueError(f"Exploiter target snapshot not found in registry: {target}")
    if registry is None or reg_data is None:
        return init_league_pool(initial_actor_params, pool_size=pool_size)

    snap_items = _sorted_snapshot_items(reg_data)
    if not snap_items:
        return init_league_pool(initial_actor_params, pool_size=pool_size)

    cache_dir = args.work_dir / "pool_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    active_exploiters = set(reg_data.get("active_exploiters", []))

    loaded_params: list[Any] = []
    loaded_ids: list[str] = []
    loaded_roles: list[int] = []
    loaded_anchors: list[bool] = []
    active_anchors = set(reg_data.get("active_anchors", []))

    if args.mode == "exploiter":
        main_items = [
            (sid, meta)
            for sid, meta in snap_items
            if meta.get("mode") == "joint" or sid in active_anchors
        ]
        if target is not None:
            main_items = [(target, reg_data["snapshots"][target])]
        for sid, meta in reversed(main_items):
            remote_prefix = str(meta.get("remote_prefix", "")).strip("/")
            if not remote_prefix:
                continue
            actor_path = _download_actor_from_registry(registry, remote_prefix, cache_dir / sid)
            if actor_path is not None:
                loaded_params.append(load_actor_weights(actor_path, initial_actor_params))
                loaded_ids.append(sid)
                loaded_roles.append(SLOT_ROLE_PFSP)
                loaded_anchors.append(True)
                break
        if not loaded_params:
            if target is not None:
                raise ValueError(f"Could not load exploiter target snapshot: {target}")
            return init_league_pool(initial_actor_params, pool_size=pool_size)

    # Load frozen anchors first so initial specialist/joint anchors are preserved in the pool
    ordered_items = [
        (sid, meta)
        for sid, meta in snap_items
        if sid in active_anchors or bool(meta.get("is_anchor", False))
    ] + [
        (sid, meta)
        for sid, meta in reversed(snap_items)
        if sid not in active_anchors and not bool(meta.get("is_anchor", False))
    ]

    for sid, meta in ordered_items:
        if len(loaded_params) >= pool_size:
            break
        if sid in loaded_ids:
            continue
        remote_prefix = str(meta.get("remote_prefix", "")).strip("/")
        if not remote_prefix:
            continue
        actor_path = _download_actor_from_registry(registry, remote_prefix, cache_dir / sid)
        if actor_path is None:
            continue
        loaded_params.append(load_actor_weights(actor_path, initial_actor_params))
        loaded_ids.append(sid)
        is_exp = meta.get("mode") == "exploiter" or sid in active_exploiters
        loaded_roles.append(SLOT_ROLE_EXPLOITER if is_exp else SLOT_ROLE_PFSP)
        loaded_anchors.append(sid in active_anchors or bool(meta.get("is_anchor", False)))

    if not loaded_params:
        return init_league_pool(initial_actor_params, pool_size=pool_size)

    n_valid = len(loaded_params)
    stacked = stack_actor_params(loaded_params, pool_size)
    win_rates = np.full((pool_size,), 0.5, dtype=np.float32)
    slot_roles = np.full((pool_size,), SLOT_ROLE_PFSP, dtype=np.int32)
    slot_roles[:n_valid] = np.asarray(loaded_roles, dtype=np.int32)
    valid_mask = np.zeros((pool_size,), dtype=bool)
    valid_mask[:n_valid] = True
    anchor_mask = np.zeros((pool_size,), dtype=bool)
    anchor_mask[:n_valid] = np.asarray(loaded_anchors, dtype=bool)
    slot_steps = np.zeros((pool_size,), dtype=np.int64)
    slot_steps[:n_valid] = np.arange(1, n_valid + 1, dtype=np.int64)
    snapshot_ids = tuple(loaded_ids + [f"pad_{i}" for i in range(n_valid, pool_size)])
    return LeaguePool(
        actor_params=stacked,
        win_rates=win_rates,
        slot_roles=slot_roles,
        valid_mask=valid_mask,
        snapshot_ids=snapshot_ids,
        anchor_mask=anchor_mask,
        slot_steps=slot_steps,
    )


def _run_smoke(
    args: argparse.Namespace,
    mesh: Any,
    registry: LeagueRegistryClient | None,
) -> int:
    from kinetix.rl.league import (
        LeagueConfig,
        allocate_opponent_blocks,
        compute_loadout_sampling_probs,
        compute_opponent_loadout_probs,
        gather_block_opponent_params,
        init_league_pool,
        make_sharded_league_train_step,
    )

    num_devices = max(1, len(list(mesh.devices.flat)))
    pool_size = args.pool_size
    envs_per_dev, rollout_len, num_epochs, num_minibatches, active_blocks = (
        _resolve_runtime_hyperparams(args, is_smoke=True)
    )
    _validate_league_shapes(envs_per_dev, pool_size, active_blocks, num_minibatches)

    total_envs = envs_per_dev * num_devices
    steps = max(2, args.max_steps) if args.max_steps is not None else 2

    env_config = curriculum_env_config(args.curriculum_stage, balance_mode=_resolve_balance_mode(args.balance_mode))
    net_config = NetworkConfig(compute_dtype=resolve_compute_dtype())
    planned_updates = 0
    if args.max_steps is not None:
        planned_updates = int(args.max_steps)
    elif args.max_env_steps is not None:
        planned_updates = max(1, math.ceil(args.max_env_steps / max(total_envs * rollout_len, 1)))
    if args.dummy_mix_interval > 0 and planned_updates > 0:
        planned_updates += planned_updates // int(args.dummy_mix_interval)
    if args.dummy_ppo_steps > 0:
        planned_updates += int(args.dummy_ppo_steps)
    lr_decay_steps = (
        planned_updates * num_epochs * num_minibatches
        if (args.lr_end_factor < 1.0 and planned_updates > 0)
        else 0
    )
    ppo_config = PPOConfig(
        num_envs=total_envs,
        rollout_len=rollout_len,
        num_minibatches=num_minibatches,
        num_epochs=num_epochs,
        ent_coef=args.ent_coef,
        lr_decay_steps=lr_decay_steps,
        lr_end_factor=args.lr_end_factor,
    )
    league_cfg = LeagueConfig(pool_size=pool_size, mode="joint", num_blocks=active_blocks, inverse_winrate_alpha=args.inverse_winrate_alpha, loadout_subset=args.loadout_subset)

    rng = jax.random.PRNGKey(args.seed)
    rng, init_key, carry_key = jax.random.split(rng, 3)
    train_state, tx = create_train_state(init_key, net_config=net_config, ppo_config=ppo_config)
    sharded_state = replicate_pytree(train_state, mesh)
    initial_loadout_probs = compute_loadout_sampling_probs(
        mode=league_cfg.mode, specialist_mask=league_cfg.specialist_mask,
        loadout_subset=league_cfg.loadout_subset,
    )
    sharded_carry = _init_sharded_carry(
        carry_key,
        num_devices,
        envs_per_dev,
        net_config,
        env_config,
        mesh,
        use_team_symmetry=ppo_config.use_team_symmetry,
        loadout_probs=initial_loadout_probs,
    )

    pool = init_league_pool(train_state.params.actor, pool_size=pool_size)
    np_rng = np.random.default_rng(args.seed)
    opp_loadout_probs = compute_opponent_loadout_probs(league_cfg)

    step_fn = make_sharded_league_train_step(
        mesh=mesh,
        net_config=net_config,
        ppo_config=ppo_config,
        env_config=env_config,
        tx=tx,
        opponent_loadout_probs=opp_loadout_probs,
    )

    block_indices, self_play_mask = allocate_opponent_blocks(pool, league_cfg, np_rng)
    block_opp_params = gather_block_opponent_params(pool.actor_params, block_indices)
    loadout_probs = compute_loadout_sampling_probs(mode=league_cfg.mode, loadout_subset=league_cfg.loadout_subset)
    sharded_block_opp = replicate_pytree(block_opp_params, mesh)
    sharded_sp_mask = replicate_pytree(jnp.asarray(self_play_mask, dtype=jnp.bool_), mesh)
    sharded_loadout_probs = replicate_pytree(loadout_probs, mesh)

    compile_start = time.monotonic()
    sharded_state, sharded_carry, metrics = step_fn(
        sharded_state,
        sharded_carry,
        sharded_block_opp,
        sharded_sp_mask,
        sharded_loadout_probs,
    )
    jax.block_until_ready(metrics)
    compile_time_s = time.monotonic() - compile_start

    zero_nan_ok = _tree_all_finite(sharded_state.params) and _tree_all_finite(metrics)

    prev_block_indices = block_indices.copy()
    prev_sp_mask = self_play_mask.copy()
    steady_steps = steps - 1
    steady_start = time.monotonic()
    for _ in range(steady_steps):
        block_indices, self_play_mask = allocate_opponent_blocks(pool, league_cfg, np_rng)
        if not np.array_equal(block_indices, prev_block_indices):
            block_opp_params = gather_block_opponent_params(pool.actor_params, block_indices)
            sharded_block_opp = replicate_pytree(block_opp_params, mesh)
            prev_block_indices = block_indices.copy()
        if not np.array_equal(self_play_mask, prev_sp_mask):
            sharded_sp_mask = replicate_pytree(jnp.asarray(self_play_mask, dtype=jnp.bool_), mesh)
            prev_sp_mask = self_play_mask.copy()
        sharded_state, sharded_carry, metrics = step_fn(
            sharded_state,
            sharded_carry,
            sharded_block_opp,
            sharded_sp_mask,
            sharded_loadout_probs,
        )
        jax.block_until_ready(metrics)
        zero_nan_ok = (
            zero_nan_ok
            and _tree_all_finite(sharded_state.params)
            and _tree_all_finite(metrics)
        )
    steady_elapsed = max(1e-6, time.monotonic() - steady_start)
    steady_sps = (steady_steps * total_envs * rollout_len) / steady_elapsed

    losses = {
        k: float(jnp.mean(v))
        for k, v in metrics.items()
        if "loss" in k or k in ("entropy", "approx_kl")
    }
    win_rate = float(jnp.mean(metrics.get("win_rate", jnp.float32(0.0))))
    zero_nan_ok = zero_nan_ok and all(math.isfinite(val) for val in losses.values())

    smoke_remote_prefix = None
    if registry is not None:
        smoke_id = f"smoke_{uuid.uuid4().hex[:10]}"
        bundle_dir = args.work_dir / smoke_id
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / "smoke_meta.json").write_text(
            json.dumps({"smoke_id": smoke_id, "mode": args.mode}, indent=2),
            encoding="utf-8",
        )
        smoke_remote_prefix = _hub_path(args.hf_prefix, f"smoke/{smoke_id}")
        registry.upload_artifact_bundle(
            bundle_dir,
            smoke_remote_prefix,
            commit_message=f"Upload smoke verification bundle {smoke_id}",
        )
        reg, _ = registry.update_registry_cas(
            lambda r: {**r, "last_smoke_id": smoke_id},
            commit_message=f"CAS smoke check {smoke_id}",
        )
        if args.cleanup_smoke:
            registry.delete_paths(
                [f"{smoke_remote_prefix}/smoke_meta.json"],
                commit_message=f"Clean up smoke bundle {smoke_id}",
            )
            reg, _ = registry.update_registry_cas(
                lambda r: {k: v for k, v in r.items() if k != "last_smoke_id"},
                commit_message=f"Clean up CAS smoke key {smoke_id}",
            )
        _emit_json(
            "hf_smoke_ok",
            repo_id=registry.repo_id,
            generation=reg.get("generation", 0),
            cleaned_up=bool(args.cleanup_smoke),
        )

    _emit_json(
        "worker_summary",
        mode=args.mode,
        **_device_summary(mesh),
        steps_done=steps,
        compile_time_s=round(compile_time_s, 4),
        steady_state_steps_per_sec=round(steady_sps, 2),
        win_rate=round(win_rate, 4),
        losses={k: round(v, 6) for k, v in losses.items()},
        zero_nan_ok=zero_nan_ok,
        smoke_remote_prefix=smoke_remote_prefix,
    )
    return 0 if zero_nan_ok else 1


def _run_league_train(
    args: argparse.Namespace,
    mesh: Any,
    registry: LeagueRegistryClient | None,
    deadline: float,
) -> int:
    if registry is not None and args.snapshot_id:
        registered, _ = registry.load_registry()
        if args.snapshot_id.strip() in registered.get("snapshots", {}):
            raise ValueError(f"Snapshot ID already registered: {args.snapshot_id.strip()!r}; use a new ID for new weights")
    from kinetix.rl.league import (
        SLOT_ROLE_EXPLOITER,
        SLOT_ROLE_PFSP,
        LeagueConfig,
        allocate_opponent_blocks,
        compute_loadout_sampling_probs,
        compute_opponent_loadout_probs,
        gather_block_opponent_params,
        insert_pool_snapshot,
        make_sharded_block_reset,
        make_sharded_league_train_step,
        update_loadout_winrates,
        update_pool_winrates,
    )

    num_devices = max(1, len(list(mesh.devices.flat)))
    pool_size = args.pool_size
    envs_per_dev, rollout_len, num_epochs, num_minibatches, active_blocks = (
        _resolve_runtime_hyperparams(args, is_smoke=False)
    )
    _validate_league_shapes(envs_per_dev, pool_size, active_blocks, num_minibatches)

    total_envs = envs_per_dev * num_devices
    env_config = curriculum_env_config(args.curriculum_stage, balance_mode=_resolve_balance_mode(args.balance_mode))
    net_config = NetworkConfig(compute_dtype=resolve_compute_dtype())
    planned_updates = 0
    if args.max_steps is not None:
        planned_updates = int(args.max_steps)
    elif args.max_env_steps is not None:
        planned_updates = max(1, math.ceil(args.max_env_steps / max(total_envs * rollout_len, 1)))
    if args.dummy_mix_interval > 0 and planned_updates > 0:
        planned_updates += planned_updates // int(args.dummy_mix_interval)
    if args.dummy_ppo_steps > 0:
        planned_updates += int(args.dummy_ppo_steps)
    lr_decay_steps = (
        planned_updates * num_epochs * num_minibatches
        if (args.lr_end_factor < 1.0 and planned_updates > 0)
        else 0
    )
    ppo_config = PPOConfig(
        num_envs=total_envs,
        rollout_len=rollout_len,
        num_minibatches=num_minibatches,
        num_epochs=num_epochs,
        ent_coef=args.ent_coef,
        lr_decay_steps=lr_decay_steps,
        lr_end_factor=args.lr_end_factor,
    )
    league_cfg = LeagueConfig(
        pool_size=pool_size,
        mode=args.mode,
        specialist_mask=args.specialist_mask,
        num_blocks=active_blocks,
        inverse_winrate_alpha=args.inverse_winrate_alpha,
        loadout_subset=args.loadout_subset,
    )

    rng = jax.random.PRNGKey(args.seed)
    rng, init_key, carry_key = jax.random.split(rng, 3)
    train_state, tx = create_train_state(init_key, net_config=net_config, ppo_config=ppo_config)

    mode_key = _mode_key(args.mode, args.specialist_mask)
    local_latest_dir = args.work_dir / "checkpoints" / "latest" / mode_key
    train_state, reg_data = _try_resume_train_state(
        args, train_state, registry, local_latest_dir, mode_key
    )
    if args.bc_warmstart_steps > 0 and int(train_state.step) == 0:
        from kinetix.rl.bc import bc_warmstart_actor

        rng, bc_key = jax.random.split(rng)
        bc_loadout_probs = compute_loadout_sampling_probs(
            mode=league_cfg.mode,
            specialist_mask=league_cfg.specialist_mask,
            alpha=league_cfg.inverse_winrate_alpha,
            loadout_subset=league_cfg.loadout_subset,
        )
        bc_actor, bc_metrics = bc_warmstart_actor(
            train_state.params.actor,
            bc_key,
            net_config=net_config,
            env_config=env_config,
            loadout_probs=bc_loadout_probs,
            num_steps=args.bc_warmstart_steps,
            bot_fn=_selected_sparring_bot(args),
        )
        train_state = train_state._replace(
            params=train_state.params._replace(actor=bc_actor)
        )
        _emit_json("bc_warmstart", steps=args.bc_warmstart_steps, **bc_metrics)
    sharded_state = replicate_pytree(train_state, mesh)
    initial_loadout_probs = compute_loadout_sampling_probs(
        mode=league_cfg.mode, specialist_mask=league_cfg.specialist_mask,
        loadout_subset=league_cfg.loadout_subset,
    )
    sharded_carry = _init_sharded_carry(
        carry_key,
        num_devices,
        envs_per_dev,
        net_config,
        env_config,
        mesh,
        use_team_symmetry=ppo_config.use_team_symmetry,
        loadout_probs=initial_loadout_probs,
    )

    dummy_step_fn: Any = None
    dummy_carry: Any = None
    dummy_opp_placeholder: Any = None
    if args.dummy_ppo_steps > 0 or args.dummy_mix_interval > 0:
        from kinetix.sim.env import make_element_masks_1v1

        dummy_fixed_masks = (
            make_element_masks_1v1(args.specialist_mask, args.specialist_mask)
            if args.mode == "specialist"
            else None
        )
        dummy_step_fn = make_sharded_train_step(
            mesh=mesh,
            net_config=net_config,
            ppo_config=ppo_config,
            env_config=env_config,
            tx=tx,
            fixed_element_masks=dummy_fixed_masks,
            opponent_policy_fn=_selected_sparring_bot(args),
            loadout_probs=initial_loadout_probs,
        )
        rng, dummy_carry_key = jax.random.split(rng)
        dummy_carry = _init_sharded_carry(
            dummy_carry_key,
            num_devices,
            envs_per_dev,
            net_config,
            env_config,
            mesh,
            use_team_symmetry=ppo_config.use_team_symmetry,
            loadout_probs=initial_loadout_probs,
        )
        dummy_opp_placeholder = replicate_pytree(train_state.params.actor, mesh)

    if args.dummy_ppo_steps > 0 and int(train_state.step) == 0:
        dummy_eps = 0.0
        dummy_wins = 0.0
        dummy_last: dict[str, Any] = {}
        for _ in range(args.dummy_ppo_steps):
            if time.monotonic() >= deadline:
                break
            sharded_state, dummy_carry, dummy_m = dummy_step_fn(
                sharded_state, dummy_carry, dummy_opp_placeholder
            )
            jax.block_until_ready(dummy_m)
            ep_n = float(jnp.mean(dummy_m.get("episodes_finished", jnp.float32(0.0))))
            ep_wr = float(jnp.mean(dummy_m.get("win_rate", jnp.float32(0.0))))
            dummy_eps += ep_n
            dummy_wins += ep_wr * ep_n
            dummy_last = dummy_m
        train_state = jax.device_get(sharded_state)
        _emit_json(
            "dummy_ppo_bootstrap",
            steps=args.dummy_ppo_steps,
            episodes_completed=int(round(dummy_eps)),
            win_rate=round(dummy_wins / max(dummy_eps, 1.0), 4),
            value_loss=round(float(jnp.mean(dummy_last.get("value_loss", jnp.float32(0.0)))), 6),
            entropy=round(float(jnp.mean(dummy_last.get("entropy", jnp.float32(0.0)))), 4),
            zero_nan_ok=_tree_all_finite(train_state.params),
        )

    pool = _build_league_pool(args, train_state.params.actor, registry, reg_data)
    np_rng = np.random.default_rng(args.seed)
    opp_loadout_probs = compute_opponent_loadout_probs(league_cfg)

    step_fn = make_sharded_league_train_step(
        mesh=mesh,
        net_config=net_config,
        ppo_config=ppo_config,
        env_config=env_config,
        tx=tx,
        opponent_loadout_probs=opp_loadout_probs,
    )
    block_reset_fn = make_sharded_block_reset(
        mesh=mesh,
        env_config=env_config,
        opponent_loadout_probs=opp_loadout_probs,
        use_team_symmetry=ppo_config.use_team_symmetry,
    )

    compile_time_s = 0.0
    steady_start = time.monotonic()
    last_ckpt_time = time.monotonic()
    ckpt_interval_s = max(1.0, args.checkpoint_interval_mins * 60.0)
    steps_done = 0
    last_metrics: dict[str, Any] = {}
    zero_nan_ok = True

    loadout_winrates = np.full((15,), 0.5, dtype=np.float32)

    from collections import deque

    prev_block_indices: np.ndarray | None = None
    prev_self_play_mask: np.ndarray | None = None
    prev_block_sids: tuple[str, ...] | None = None
    refresh_interval = max(1, int(os.environ.get("KINETIX_OPPONENT_REFRESH_INTERVAL", "64")))
    cached_opp_key: tuple[tuple[int, ...], tuple[str, ...]] | None = None
    cached_sp_mask: np.ndarray | None = None
    cached_loadout_probs: np.ndarray | None = None
    sharded_block_opp: Any = None
    sharded_sp_mask: Any = None
    sharded_loadout_probs: Any = None
    total_episodes_completed = 0.0
    ep_window: deque[tuple[float, float]] = deque(maxlen=20)
    best_eval_score = -1.0
    best_params: RLParams | None = None

    while True:
        if args.max_steps is not None and steps_done >= args.max_steps:
            break
        if (
            args.max_env_steps is not None
            and (steps_done * total_envs * rollout_len) >= args.max_env_steps
        ):
            break
        if time.monotonic() >= deadline:
            break

        if (
            prev_block_indices is None
            or prev_self_play_mask is None
            or (steps_done % refresh_interval == 0)
        ):
            block_indices, self_play_mask = allocate_opponent_blocks(pool, league_cfg, np_rng)
        else:
            block_indices = prev_block_indices
            self_play_mask = prev_self_play_mask

        loadout_probs = compute_loadout_sampling_probs(
            loadout_winrates=loadout_winrates if league_cfg.mode == "joint" else None,
            mode=league_cfg.mode,
            specialist_mask=league_cfg.specialist_mask,
            alpha=league_cfg.inverse_winrate_alpha,
            loadout_subset=league_cfg.loadout_subset,
        )
        loadout_probs_np = np.asarray(loadout_probs, dtype=np.float32)
        if (
            sharded_loadout_probs is None
            or cached_loadout_probs is None
            or not np.array_equal(loadout_probs_np, cached_loadout_probs)
        ):
            sharded_loadout_probs = replicate_pytree(loadout_probs, mesh)
            cached_loadout_probs = loadout_probs_np

        cur_block_sids = tuple(pool.snapshot_ids[int(i)] for i in block_indices)
        if prev_block_indices is not None and prev_self_play_mask is not None:
            sid_changed = (
                np.array(
                    [a != b for a, b in zip(cur_block_sids, prev_block_sids)],
                    dtype=bool,
                )
                if prev_block_sids is not None
                else np.zeros_like(self_play_mask, dtype=bool)
            )
            changed_blocks = (
                (block_indices != prev_block_indices)
                | (self_play_mask != prev_self_play_mask)
                | sid_changed
            )
            if bool(np.any(changed_blocks)):
                rng, k_reset = jax.random.split(rng)
                sharded_carry = block_reset_fn(
                    sharded_carry,
                    jnp.asarray(changed_blocks, dtype=jnp.bool_),
                    k_reset,
                    sharded_loadout_probs,
                )
        else:
            rng, k_reset = jax.random.split(rng)
            sharded_carry = block_reset_fn(
                sharded_carry,
                jnp.ones((active_blocks,), dtype=jnp.bool_),
                k_reset,
                sharded_loadout_probs,
            )
        prev_block_indices = block_indices.copy()
        prev_self_play_mask = self_play_mask.copy()
        prev_block_sids = cur_block_sids

        opp_key = (tuple(int(i) for i in block_indices), pool.snapshot_ids)
        if sharded_block_opp is None or opp_key != cached_opp_key:
            block_opp_params = gather_block_opponent_params(pool.actor_params, block_indices)
            sharded_block_opp = replicate_pytree(block_opp_params, mesh)
            cached_opp_key = opp_key

        if (
            sharded_sp_mask is None
            or cached_sp_mask is None
            or not np.array_equal(self_play_mask, cached_sp_mask)
        ):
            sharded_sp_mask = replicate_pytree(
                jnp.asarray(self_play_mask, dtype=jnp.bool_), mesh
            )
            cached_sp_mask = self_play_mask.copy()

        t0 = time.monotonic()
        sharded_state, sharded_carry, metrics = step_fn(
            sharded_state,
            sharded_carry,
            sharded_block_opp,
            sharded_sp_mask,
            sharded_loadout_probs,
        )
        jax.block_until_ready(metrics)
        dt = time.monotonic() - t0
        if steps_done == 0:
            compile_time_s = dt
            steady_start = time.monotonic()
        steps_done += 1
        last_metrics = metrics
        zero_nan_ok = zero_nan_ok and _tree_all_finite(metrics)
        step_eps = float(jnp.mean(metrics.get("episodes_finished", jnp.float32(0.0))))
        step_wr = float(jnp.mean(metrics.get("win_rate", jnp.float32(0.0))))
        total_episodes_completed += step_eps
        if step_eps > 0.0:
            ep_window.append((step_wr * step_eps, step_eps))

        if (
            dummy_step_fn is not None
            and args.dummy_mix_interval > 0
            and (steps_done % args.dummy_mix_interval == 0)
        ):
            sharded_state, dummy_carry, dummy_mix_m = dummy_step_fn(
                sharded_state, dummy_carry, dummy_opp_placeholder
            )
            jax.block_until_ready(dummy_mix_m)
            zero_nan_ok = zero_nan_ok and _tree_all_finite(dummy_mix_m)

        pool = update_pool_winrates(
            pool,
            block_indices,
            np.asarray(metrics["block_wins"], dtype=np.float64),
            np.asarray(metrics["block_episodes"], dtype=np.float64),
            self_play_mask=self_play_mask,
            ema_decay=league_cfg.winrate_ema_decay,
        )
        loadout_winrates = update_loadout_winrates(
            loadout_winrates,
            np.asarray(metrics["loadout_wins"], dtype=np.float64),
            np.asarray(metrics["loadout_episodes"], dtype=np.float64),
            ema_decay=league_cfg.winrate_ema_decay,
        )

        if (
            args.pool_snapshot_interval_steps > 0
            and steps_done % args.pool_snapshot_interval_steps == 0
        ):
            host_actor = jax.device_get(sharded_state.params.actor)
            pool = insert_pool_snapshot(
                pool,
                host_actor,
                snapshot_id=f"{mode_key}_step{steps_done}",
                role=SLOT_ROLE_EXPLOITER if args.mode == "exploiter" else SLOT_ROLE_PFSP,
                is_anchor=False,
            )

        if args.eval_interval_steps > 0 and steps_done % args.eval_interval_steps == 0:
            host_eval_state = jax.device_get(sharded_state)
            eval_res = _run_inline_league_eval(
                args,
                host_eval_state.params.actor,
                net_config=net_config,
                env_config=env_config,
                registry=registry,
                step_num=int(host_eval_state.step),
                last_metrics=last_metrics,
                zero_nan_ok=zero_nan_ok,
                output_path=None,
            )
            if eval_res is not None:
                score = float(
                    eval_res.get("overall_win_rate", eval_res.get("win_rate", -1.0))
                )
                if score > best_eval_score:
                    best_eval_score = score
                    best_params = host_eval_state.params

        if time.monotonic() - last_ckpt_time >= ckpt_interval_s:
            host_state = jax.device_get(sharded_state)
            save_checkpoint(
                local_latest_dir,
                host_state.params,
                opt_state=host_state.opt_state,
                step=int(host_state.step),
                metadata={
                    "mode": args.mode,
                    "specialist_mask": args.specialist_mask,
                    "steps_done": steps_done,
                },
            )
            if registry is not None:
                registry.upload_artifact_bundle(
                    local_latest_dir,
                    _hub_path(args.hf_prefix, f"checkpoints/latest/{mode_key}"),
                    commit_message=f"Checkpoint {mode_key} step {int(host_state.step)}",
                )
            last_ckpt_time = time.monotonic()

    steady_steps = max(1, steps_done - 1)
    steady_elapsed = max(1e-6, time.monotonic() - steady_start)
    steady_sps = (steady_steps * total_envs * rollout_len) / steady_elapsed

    host_state = jax.device_get(sharded_state)
    final_step = int(host_state.step)
    will_run_final_eval = args.run_final_eval or (registry is not None and (args.register_as_anchor or args.mode == "joint"))
    if best_params is not None and will_run_final_eval:
        final_check = _run_inline_league_eval(
            args,
            host_state.params.actor,
            net_config=net_config,
            env_config=env_config,
            registry=registry,
            step_num=final_step,
            last_metrics=last_metrics,
            zero_nan_ok=zero_nan_ok,
            output_path=None,
        )
        final_score = (
            float(final_check.get("overall_win_rate", final_check.get("win_rate", -1.0)))
            if final_check is not None
            else -1.0
        )
        if best_eval_score > final_score:
            _emit_json(
                "restored_best_checkpoint",
                best_eval_score=round(best_eval_score, 4),
                final_score=round(final_score, 4),
            )
            host_state = host_state._replace(params=best_params)
    save_checkpoint(
        local_latest_dir,
        host_state.params,
        opt_state=host_state.opt_state,
        step=final_step,
        metadata={
            "mode": args.mode,
            "specialist_mask": args.specialist_mask,
            "steps_done": steps_done,
        },
    )

    snap_id = (
        args.snapshot_id.strip()
        if args.snapshot_id and args.snapshot_id.strip()
        else f"{mode_key}_{uuid.uuid4().hex[:8]}"
    )
    snap_dir = args.work_dir / "snapshots" / snap_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    save_actor_weights(
        snap_dir / "actor.msgpack",
        host_state.params.actor,
        metadata={
            "snapshot_id": snap_id,
            "mode": args.mode,
            "specialist_mask": args.specialist_mask,
            "step": final_step,
        },
    )
    save_checkpoint(
        snap_dir,
        host_state.params,
        step=final_step,
        metadata={
            "snapshot_id": snap_id,
            "mode": args.mode,
            "specialist_mask": args.specialist_mask,
            "steps_done": steps_done,
        },
    )
    save_checkpoint(
        snap_dir / "checkpoint",
        host_state.params,
        opt_state=host_state.opt_state,
        step=final_step,
        metadata={
            "snapshot_id": snap_id,
            "mode": args.mode,
            "specialist_mask": args.specialist_mask,
            "steps_done": steps_done,
        },
    )

    losses = {
        k: float(jnp.mean(v))
        for k, v in last_metrics.items()
        if "loss" in k or k in ("entropy", "approx_kl")
    }
    win_eps = sum(e for _, e in ep_window)
    win_wins = sum(w for w, _ in ep_window)
    win_rate = (
        (win_wins / win_eps)
        if win_eps > 0.0
        else float(jnp.mean(last_metrics.get("win_rate", jnp.float32(0.0))))
    )
    episodes_completed = int(round(total_episodes_completed))
    zero_nan_ok = (
        zero_nan_ok
        and _tree_all_finite(host_state.params)
        and all(math.isfinite(val) for val in losses.values())
    )

    eval_payload = None
    if will_run_final_eval:
        eval_filename = (
            "specialist_eval.json" if args.mode == "specialist" else "joint_eval.json"
        )
        final_eval_path = args.work_dir / eval_filename
        eval_payload = _run_inline_league_eval(
            args,
            host_state.params.actor,
            net_config=net_config,
            env_config=env_config,
            registry=registry,
            step_num=final_step,
            last_metrics=last_metrics,
            zero_nan_ok=zero_nan_ok,
            output_path=final_eval_path,
        )
        if eval_payload is not None and final_eval_path.exists():
            (snap_dir / eval_filename).write_text(
                final_eval_path.read_text(encoding="utf-8"), encoding="utf-8"
            )

    if registry is not None:
        remote_prefix = _hub_path(args.hf_prefix, f"snapshots/{snap_id}")
        reg, _ = registry.load_registry()
        if snap_id in reg.get("snapshots", {}):
            raise ValueError(f"Snapshot ID already registered: {snap_id!r}; refusing to replace its weights")
        estimated_elo = _finite_elo(eval_payload.get("estimated_elo")) if eval_payload is not None else None
        registry.upload_artifact_bundle(
            local_latest_dir,
            _hub_path(args.hf_prefix, f"checkpoints/latest/{mode_key}"),
            commit_message=f"Update latest checkpoint {mode_key} step {final_step}",
        )
        registry.upload_artifact_bundle(
            snap_dir,
            remote_prefix,
            commit_message=f"Upload {snap_id} ({args.mode})",
        )
        registry.register_snapshot(
            snap_id,
            {
                "mode": args.mode,
                "balance_mode": args.balance_mode,
                "specialist_mask": args.specialist_mask,
                "steps_done": steps_done,
                "step": final_step,
                "win_rate": round(win_rate, 4),
                "remote_prefix": remote_prefix,
                "is_anchor": _qualifies_as_anchor(eval_payload),
                **({"estimated_elo": estimated_elo} if estimated_elo is not None else {}),
            },
            is_anchor=_qualifies_as_anchor(eval_payload),
            is_exploiter=(args.mode == "exploiter"),
        )

    _emit_json(
        "worker_summary",
        mode=args.mode,
        **_device_summary(mesh),
        steps_done=steps_done,
        optimizer_step=final_step,
        compile_time_s=round(compile_time_s, 4),
        steady_state_steps_per_sec=round(steady_sps, 2),
        win_rate=round(win_rate, 4),
        episodes_completed=episodes_completed,
        losses={k: round(v, 6) for k, v in losses.items()},
        zero_nan_ok=zero_nan_ok,
        snapshot_id=snap_id,
    )
    return 0 if zero_nan_ok else 1


def _selected_sparring_bot(args: argparse.Namespace):
    return sparring_bot_action if args.sparring_bot == "sparring" else dummy_bot_action


def _qualifies_as_anchor(report: dict[str, Any] | None) -> bool:
    return report is not None and float(report.get("vs_sparring_bot", 0.0)) >= 0.75


def _finite_elo(value: Any) -> float | None:
    try:
        rating = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return rating if math.isfinite(rating) else None


def _persist_snapshot_elo(
    registry: LeagueRegistryClient, snapshot_id: str, report: dict[str, Any],
) -> None:
    rating = _finite_elo(report.get("estimated_elo"))
    if rating is None or not report.get("total_matches", 0):
        return

    def _mutate(reg: dict[str, Any]) -> dict[str, Any]:
        meta = reg.get("snapshots", {}).get(snapshot_id)
        if meta is not None and _finite_elo(meta.get("estimated_elo")) is None:
            meta["estimated_elo"] = rating
        return reg

    registry.update_registry_cas(_mutate, commit_message=f"Calibrate snapshot {snapshot_id}")


def _load_specialist_anchors_from_registry(
    args: argparse.Namespace,
    net_config: NetworkConfig,
    registry: LeagueRegistryClient | None,
) -> tuple[dict[str, Any], dict[str, int], dict[str, float]]:
    """Load registered opponent actors, specialist masks, and calibrated ratings."""
    if registry is None:
        return {}, {}, {}
    reg, _ = registry.load_registry()
    active_anchors = set(reg.get("active_anchors", []))
    template_actor = init_rl_params(jax.random.PRNGKey(args.seed), net_config).actor
    cache_dir = args.work_dir / "eval_cache" / "anchors"
    anchors: dict[str, Any] = {}
    anchor_masks: dict[str, int] = {}
    anchor_elos: dict[str, float] = {}
    items = reversed(_sorted_snapshot_items(reg)) if args.mode == "eval" else _sorted_snapshot_items(reg)
    for sid, meta in items:
        if sid == getattr(args, "_eval_snapshot_id", args.snapshot_id):
            continue
        if args.mode == "eval":
            if not (bool(meta.get("is_anchor", False)) or bool(meta.get("is_exploiter", False))
                    or meta.get("mode") in ("specialist", "anchor", "joint", "exploiter")):
                continue
            if len(anchors) >= 8:
                break
        else:
            if not (bool(meta.get("is_anchor", False)) or sid in active_anchors):
                continue
        remote_prefix = str(meta.get("remote_prefix", "")).strip("/")
        if not remote_prefix:
            continue
        actor_path = _download_actor_from_registry(registry, remote_prefix, cache_dir / sid)
        if actor_path is not None:
            anchors[sid] = load_actor_weights(actor_path, template_actor)
            rating = _finite_elo(meta.get("estimated_elo"))
            if rating is not None:
                anchor_elos[sid] = rating
            if meta.get("mode") == "specialist" and meta.get("specialist_mask") is not None:
                anchor_masks[sid] = int(meta["specialist_mask"])
    return anchors, anchor_masks, anchor_elos


def _run_inline_league_eval(
    args: argparse.Namespace,
    actor_params: Any,
    *,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    registry: LeagueRegistryClient | None,
    step_num: int,
    last_metrics: dict[str, Any],
    zero_nan_ok: bool,
    output_path: Path | None = None,
) -> dict[str, Any] | None:
    from kinetix.rl.eval import evaluate_specialist_vs_dummy, evaluate_vs_anchors

    if args.mode == "specialist":
        report = evaluate_specialist_vs_dummy(
            actor_params,
            _selected_sparring_bot(args),
            specialist_mask=args.specialist_mask,
            net_config=net_config,
            env_config=env_config,
            matches_per_opponent=16,
            max_ticks=_resolve_eval_max_ticks(args, env_config),
            seed=args.seed + step_num,
        )
        if args.sparring_bot == "sparring":
            report["vs_sparring_bot"] = report["win_rate"]
        else:
            report["vs_sparring_bot"] = evaluate_specialist_vs_dummy(
                actor_params, sparring_bot_action, specialist_mask=args.specialist_mask,
                net_config=net_config, env_config=env_config, matches_per_opponent=16,
                max_ticks=_resolve_eval_max_ticks(args, env_config), seed=args.seed + step_num,
            )["win_rate"]
        report["step"] = int(step_num)
        if args.eval_greedy:
            report["greedy"] = evaluate_specialist_vs_dummy(
                actor_params, _selected_sparring_bot(args), specialist_mask=args.specialist_mask,
                net_config=net_config, env_config=env_config, matches_per_opponent=16,
                max_ticks=_resolve_eval_max_ticks(args, env_config), seed=args.seed + step_num, eval_temperature=0.0,
            )
        _emit_json("specialist_eval", **report)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if args.mode == "joint":
        anchors: dict[str, Any] = {"dummy_bot": dummy_bot_action, "sparring_bot": sparring_bot_action}
        spec_anchors, spec_masks, anchor_elos = _load_specialist_anchors_from_registry(
            args, net_config, registry
        )
        anchors.update(spec_anchors)
        anchor_report = evaluate_vs_anchors(
            actor_params,
            anchors,
            net_config=net_config,
            env_config=env_config,
            matches_per_anchor=24,
            max_ticks=_resolve_eval_max_ticks(args, env_config),
            seed=args.seed + step_num,
            anchor_elos=anchor_elos,
            anchor_masks=spec_masks, loadout_masks=_active_loadout_masks(args),
        )
        value_loss = float(jnp.mean(last_metrics.get("value_loss", jnp.float32(0.0))))
        entropy = float(jnp.mean(last_metrics.get("entropy", jnp.float32(0.0))))
        payload = {
            "step": int(step_num),
            "value_loss": round(value_loss, 6),
            "entropy": round(entropy, 6),
            "zero_nan_ok": bool(zero_nan_ok),
            **anchor_report,
        }
        payload["vs_sparring_bot"] = anchor_report["per_anchor_win_rate"]["sparring_bot"]
        if args.eval_greedy:
            payload["greedy"] = evaluate_vs_anchors(
                actor_params, anchors, net_config=net_config, env_config=env_config,
                matches_per_anchor=24, max_ticks=_resolve_eval_max_ticks(args, env_config),
                anchor_elos=anchor_elos,
                seed=args.seed + step_num, anchor_masks=spec_masks, loadout_masks=_active_loadout_masks(args), eval_temperature=0.0,
            )
        _emit_json("joint_eval", **payload)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    return None


def _try_load_train_state_params(
    path: Path,
    template: RLParams,
) -> RLParams | None:
    if not path.exists():
        return None
    import flax.serialization as serialization

    ts_template = TrainState(params=template, opt_state=None, step=jnp.int32(0))
    try:
        restored = serialization.from_bytes(ts_template, path.read_bytes())
        return _cast_to_target_dtypes(restored.params, template)
    except Exception:
        try:
            restored_p = serialization.from_bytes(template, path.read_bytes())
            return _cast_to_target_dtypes(restored_p, template)
        except Exception:
            return None


def _load_params_from_local_dir(dir_path: Path, template: RLParams) -> RLParams | None:
    if (dir_path / "params.msgpack").exists() and (dir_path / "meta.json").exists():
        return load_checkpoint(dir_path, template).params
    if (dir_path / "checkpoint" / "params.msgpack").exists() and (
        dir_path / "checkpoint" / "meta.json"
    ).exists():
        return load_checkpoint(dir_path / "checkpoint", template).params
    ts_params = _try_load_train_state_params(dir_path / "train_state.msgpack", template)
    if ts_params is not None:
        return ts_params
    if (dir_path / "actor.msgpack").exists():
        _emit_json(
            "eval_warning",
            warning="critic_uninitialized",
            path=str(dir_path / "actor.msgpack"),
        )
        actor = load_actor_weights(dir_path / "actor.msgpack", template.actor)
        return RLParams(actor=actor, critic=template.critic)
    return None


def _download_train_state_from_registry(
    registry: LeagueRegistryClient,
    remote_prefix: str,
    dest_dir: Path,
) -> Path | None:
    prefix = remote_prefix.strip("/")
    try:
        downloaded = registry.backend.download_file(
            registry.repo_id,
            f"{prefix}/train_state.msgpack",
            dest_dir,
            repo_type=registry.repo_type,
        )
        return downloaded if downloaded.exists() else None
    except Exception:
        return None


def _load_eval_params(
    args: argparse.Namespace,
    net_config: NetworkConfig,
    registry: LeagueRegistryClient | None,
) -> RLParams:
    if args.snapshot_id and args.checkpoint_dir is not None:
        raise ValueError("Use either --snapshot-id or --checkpoint-dir, not both; snapshot identity would be ambiguous")
    if args.snapshot_id and registry is None:
        raise ValueError(f"Cannot load requested snapshot {args.snapshot_id!r} without a registry")
    template = init_rl_params(jax.random.PRNGKey(args.seed), net_config)

    if args.checkpoint_dir is not None:
        loaded = _load_params_from_local_dir(args.checkpoint_dir, template)
        if loaded is not None:
            return loaded

    if registry is not None:
        reg, _ = registry.load_registry()
        eval_cache = args.work_dir / "eval_cache"
        snap_items = _sorted_snapshot_items(reg)
        if args.snapshot_id:
            candidates = [(sid, meta) for sid, meta in snap_items if sid == args.snapshot_id]
            if not candidates:
                raise ValueError(f"Requested snapshot {args.snapshot_id!r} not found in registry")
        else:
            eval_mode = getattr(args, "eval_mode", "joint")
            if eval_mode != "any":
                candidates = [
                    (sid, meta)
                    for sid, meta in reversed(snap_items)
                    if meta.get("mode") == eval_mode
                ]
            else:
                candidates = list(reversed(snap_items))

        for sid, meta in candidates:
            remote_prefix = str(meta.get("remote_prefix", "")).strip("/")
            if not remote_prefix:
                continue
            sid_dir = eval_cache / sid
            if _download_checkpoint_from_registry(registry, remote_prefix, sid_dir):
                args._eval_snapshot_id = sid
                return load_checkpoint(sid_dir, template).params
            ckpt_dir = sid_dir / "checkpoint"
            if _download_checkpoint_from_registry(registry, f"{remote_prefix}/checkpoint", ckpt_dir):
                args._eval_snapshot_id = sid
                return load_checkpoint(ckpt_dir, template).params
            ts_path = _download_train_state_from_registry(registry, remote_prefix, sid_dir)
            if ts_path is not None:
                ts_params = _try_load_train_state_params(ts_path, template)
                if ts_params is not None:
                    args._eval_snapshot_id = sid
                    return ts_params
            actor_path = _download_actor_from_registry(registry, remote_prefix, sid_dir)
            if actor_path is not None:
                _emit_json(
                    "eval_warning",
                    warning="critic_uninitialized",
                    snapshot_id=sid,
                )
                actor = load_actor_weights(actor_path, template.actor)
                args._eval_snapshot_id = sid
                return RLParams(actor=actor, critic=template.critic)

        if args.snapshot_id:
            raise FileNotFoundError(f"No loadable weights for requested snapshot {args.snapshot_id!r}")
        eval_mode = getattr(args, "eval_mode", "joint")
        if eval_mode != "any" and not args.snapshot_id:
            latest_cache = eval_cache / f"latest_{eval_mode}"
            if _download_checkpoint_from_registry(
                registry, _hub_path(args.hf_prefix, f"checkpoints/latest/{eval_mode}"), latest_cache
            ):
                return load_checkpoint(latest_cache, template).params

    latest_root = args.work_dir / "checkpoints" / "latest"
    if latest_root.is_dir():
        eval_mode = getattr(args, "eval_mode", "joint")
        if eval_mode != "any" and (latest_root / eval_mode / "params.msgpack").exists():
            return load_checkpoint(latest_root / eval_mode, template).params
        for candidate in sorted(latest_root.iterdir()):
            if candidate.is_dir() and (candidate / "params.msgpack").exists():
                return load_checkpoint(candidate, template).params

    return template


def _run_eval_mode(
    args: argparse.Namespace,
    mesh: Any,
    registry: LeagueRegistryClient | None,
) -> int:
    from kinetix.rl.eval import (
        curate_top_drama_replays,
        evaluate_15x15_round_robin,
        evaluate_loadout_gate,
        evaluate_vs_anchors,
    )
    from kinetix.sim.env import make_element_masks_1v1

    t0 = time.monotonic()
    net_config = NetworkConfig(compute_dtype=resolve_compute_dtype())
    env_config = curriculum_env_config(args.curriculum_stage, balance_mode=_resolve_balance_mode(args.balance_mode))
    rl_params = _load_eval_params(args, net_config, registry)

    loadout_masks = _active_loadout_masks(args)
    full_round_robin = args.loadout_subset == "all" or args.full_round_robin
    eval_result = evaluate_15x15_round_robin(
        rl_params.actor,
        net_config=net_config,
        env_config=env_config,
        matches_per_pair=args.eval_matches_per_pair,
        max_ticks=_resolve_eval_max_ticks(args, env_config),
        seed=args.seed,
    ) if full_round_robin else None
    anchors: dict[str, Any] = {"dummy_bot": dummy_bot_action, "sparring_bot": sparring_bot_action}
    spec_anchors, spec_masks, anchor_elos = _load_specialist_anchors_from_registry(
        args, net_config, registry
    )
    anchors.update(spec_anchors)
    anchor_report = evaluate_vs_anchors(
        rl_params.actor,
        anchors,
        net_config=net_config,
        env_config=env_config,
        matches_per_anchor=max(4, args.eval_matches_per_pair * 4),
        max_ticks=_resolve_eval_max_ticks(args, env_config),
        seed=args.seed,
        anchor_elos=anchor_elos,
        anchor_masks=spec_masks, loadout_masks=_active_loadout_masks(args),
    )

    eval_dict = eval_result.to_dict() if eval_result is not None else {}
    if getattr(args, "_eval_snapshot_id", None) is not None:
        eval_dict["snapshot_id"] = args._eval_snapshot_id
    for label, temperature in (("stochastic", 1.0), ("greedy", 0.0)):
        gate = evaluate_loadout_gate(
            rl_params.actor, env_config, loadout_masks, net_config=net_config,
            matches_per_loadout=max(4, args.eval_matches_per_pair * 4),
            max_ticks=_resolve_eval_max_ticks(args, env_config), temperature=temperature,
            key=jax.random.PRNGKey(args.seed),
        )
        eval_dict[f"loadout_gate_{label}"] = gate
        print(f"Loadout gate ({label}): mask  matches  win     draw    loss    z_max   flip_10hz")
        for mask, result in gate["per_loadout"].items():
            behavior = result["behavioral"]
            print(f"{mask:>5}  {result['matches']:>7}  {result['win_rate']:.3f}   {result['draw_rate']:.3f}   {result['loss_rate']:.3f}   {behavior['air_z_max']:.3f}   {behavior['sharp_flip_rate_10hz']:.3f}")
    eval_dict["anchor_eval"] = anchor_report
    if args.eval_greedy:
        greedy = evaluate_15x15_round_robin(
            rl_params.actor, net_config=net_config, env_config=env_config,
            matches_per_pair=args.eval_matches_per_pair, max_ticks=_resolve_eval_max_ticks(args, env_config),
            seed=args.seed, eval_temperature=0.0,
        ).to_dict() if full_round_robin else {}
        greedy["anchor_eval"] = evaluate_vs_anchors(
            rl_params.actor, anchors, net_config=net_config, env_config=env_config,
            matches_per_anchor=max(4, args.eval_matches_per_pair * 4),
            max_ticks=_resolve_eval_max_ticks(args, env_config), seed=args.seed, anchor_masks=spec_masks, loadout_masks=_active_loadout_masks(args),
            anchor_elos=anchor_elos,
            eval_temperature=0.0,
        )
        eval_dict["greedy"] = greedy
    eval_report_path = args.work_dir / "eval_report.json"
    eval_report_path.write_text(json.dumps(eval_dict, indent=2), encoding="utf-8")

    replays_dir = args.work_dir / "curated_replays"
    replays_dir.mkdir(parents=True, exist_ok=True)
    opponent_specs = [
        {
            "label": "spec_fire_vs_water",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(1, 2),
        },
        {
            "label": "spec_earth_vs_air",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(4, 8),
        },
        {
            "label": "hybrid_fe_vs_wa",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(5, 10),
        },
        {
            "label": "hybrid_fw_vs_ea",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(3, 12),
        },
        {
            "label": "avatar_vs_fire",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(15, 1),
        },
        {
            "label": "avatar_vs_water",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(15, 2),
        },
        {
            "label": "avatar_vs_earth",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(15, 4),
        },
        {
            "label": "avatar_vs_air",
            "actor_params": rl_params.actor,
            "element_masks": make_element_masks_1v1(15, 8),
        },
        {
            "label": "vs_dummy_bot",
            "policy_fn": dummy_bot_action,
            "element_masks": make_element_masks_1v1(15, 1),
        },
    ]
    if args.export_gate_replays or args.loadout_subset != "all":
        opponent_specs = []
        for i, mask in enumerate(loadout_masks):
            opponent = loadout_masks[(i + 1) % len(loadout_masks)]
            for kind, policy in (("sparring", {"policy_fn": sparring_bot_action}),
                                 ("self_play", {"actor_params": rl_params.actor})):
                opponent_specs.append({
                    "label": f"{kind}_{mask}_vs_{opponent}", **policy,
                    "element_masks": make_element_masks_1v1(mask, opponent),
                })
    curated = curate_top_drama_replays(
        rl_params,
        opponent_specs,
        top_k=len(opponent_specs) if args.export_gate_replays or args.loadout_subset != "all" else 5,
        net_config=net_config,
        env_config=env_config,
        max_ticks=_resolve_eval_max_ticks(args, env_config),
        seed=args.seed,
        output_dir=replays_dir,
    )

    if registry is not None:
        if any(replays_dir.iterdir()):
            registry.upload_artifact_bundle(
                replays_dir,
                _hub_path(args.hf_prefix, f"replays/eval_{int(time.time())}"),
                commit_message="Upload curated high-drama .kxr replays",
            )
        report_dir = args.work_dir / "eval_report_bundle"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "eval_report.json").write_text(
            eval_report_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        report_sub = args.snapshot_id or "latest"
        registry.upload_artifact_bundle(
            report_dir,
            _hub_path(args.hf_prefix, f"eval_reports/{report_sub}"),
            commit_message=f"Upload eval_report.json for {report_sub}",
        )
        registry.record_eval_report(eval_dict)
        snapshot_id = getattr(args, "_eval_snapshot_id", None)
        if snapshot_id is not None:
            _persist_snapshot_elo(registry, snapshot_id, anchor_report)

    elapsed = time.monotonic() - t0
    mean_win_rate = float(np.mean(eval_result.win_matrix)) if eval_result is not None else eval_dict["loadout_gate_stochastic"]["overall"]["win_rate"]
    _emit_json(
        "worker_summary",
        mode="eval",
        **_device_summary(mesh),
        compile_time_s=round(elapsed, 4),
        steady_state_steps_per_sec=0.0,
        win_rate=round(mean_win_rate, 4),
        losses={},
        zero_nan_ok=True,
        curated_count=len(curated),
        eval_report_path=str(eval_report_path),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    configure_jax_fp32()
    mesh = create_device_mesh()
    deadline, safety_margin_min = compute_deadline(args.wall_clock_minutes)

    hf_token = os.environ.get("HF_TOKEN") or None
    registry = (
        LeagueRegistryClient(args.hf_repo, token=hf_token, namespace=args.hf_prefix)
        if args.hf_repo
        else None
    )

    _emit_json(
        "worker_start",
        mode=args.mode,
        **_device_summary(mesh),
        hf_repo=args.hf_repo,
        wall_clock_minutes=args.wall_clock_minutes,
        safety_margin_minutes=round(safety_margin_min, 2),
        balance_mode=args.balance_mode,
    )

    if args.mode == "smoke":
        return _run_smoke(args, mesh, registry)
    if args.mode in ("specialist", "joint", "exploiter"):
        return _run_league_train(args, mesh, registry, deadline)
    if args.mode == "eval":
        return _run_eval_mode(args, mesh, registry)

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    sys.exit(main())
