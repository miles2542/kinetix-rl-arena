"""Cross-platform PyTree checkpointing (msgpack + JSON) and TPU FP32 guard."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax.serialization as serialization
import jax
import jax.numpy as jnp

CHECKPOINT_FORMAT_VERSION: int = 1
ARCH_VERSION: int = 3


def configure_jax_fp32() -> None:
    """Enforce FP32 default matmul precision (guards TPU v5e-8 MXU bfloat16 downcast)."""
    jax.config.update("jax_default_matmul_precision", "float32")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _cast_to_target_dtypes(restored: Any, target: Any) -> Any:
    """Ensure restored arrays match target PyTree dtypes, JAX array type, and sharding."""

    def _convert(val: Any, ref: Any) -> Any:
        if isinstance(ref, jax.Array):
            arr = jnp.asarray(val, dtype=ref.dtype)
            return jax.device_put(arr, ref.sharding)
        if isinstance(ref, jnp.ndarray):
            return jnp.asarray(val, dtype=ref.dtype)
        return val

    return jax.tree.map(_convert, restored, target)


@dataclass(frozen=True)
class CheckpointData:
    """Loaded checkpoint payload."""

    params: Any
    opt_state: Any | None
    step: int
    metadata: dict[str, Any]


def save_checkpoint(
    directory: str | Path,
    params: Any,
    *,
    opt_state: Any | None = None,
    step: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save params, optional optimizer state, and JSON metadata to a directory."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    params_bytes = serialization.to_bytes(params)
    _atomic_write_bytes(out_dir / "params.msgpack", params_bytes)

    has_opt_state = opt_state is not None
    if has_opt_state:
        opt_bytes = serialization.to_bytes(opt_state)
        _atomic_write_bytes(out_dir / "opt_state.msgpack", opt_bytes)

    meta_payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "arch_version": ARCH_VERSION,
        "step": int(step),
        "has_opt_state": has_opt_state,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    _atomic_write_bytes(
        out_dir / "meta.json",
        json.dumps(meta_payload, indent=2, sort_keys=True).encode("utf-8"),
    )
    return out_dir


def load_checkpoint(
    directory: str | Path,
    target_params: Any,
    *,
    target_opt_state: Any | None = None,
) -> CheckpointData:
    """Restore params (and optional opt_state) matching target PyTree structures."""
    in_dir = Path(directory)
    meta_path = in_dir / "meta.json"
    params_path = in_dir / "params.msgpack"
    if not meta_path.exists() or not params_path.exists():
        raise FileNotFoundError(f"Incomplete checkpoint directory: {in_dir}")

    meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt_arch_version = meta_payload.get("arch_version")
    if ckpt_arch_version != ARCH_VERSION:
        raise ValueError(
            f"Incompatible checkpoint arch_version: expected {ARCH_VERSION}, "
            f"got {ckpt_arch_version!r} in {in_dir}"
        )
    restored_params = serialization.from_bytes(target_params, params_path.read_bytes())
    restored_params = _cast_to_target_dtypes(restored_params, target_params)

    restored_opt = None
    opt_path = in_dir / "opt_state.msgpack"
    if target_opt_state is not None and opt_path.exists():
        restored_opt = serialization.from_bytes(target_opt_state, opt_path.read_bytes())
        restored_opt = _cast_to_target_dtypes(restored_opt, target_opt_state)

    return CheckpointData(
        params=restored_params,
        opt_state=restored_opt,
        step=int(meta_payload.get("step", 0)),
        metadata=dict(meta_payload.get("metadata", {})),
    )


def save_actor_weights(
    path: str | Path,
    actor_params: Any,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save standalone actor parameters (lightweight league snapshot) + optional sidecar JSON."""
    out_path = Path(path)
    _atomic_write_bytes(out_path, serialization.to_bytes(actor_params))
    if metadata is not None:
        meta_path = out_path.with_suffix(out_path.suffix + ".json")
        actor_meta = dict(metadata)
        actor_meta.setdefault("arch_version", ARCH_VERSION)
        _atomic_write_bytes(
            meta_path,
            json.dumps(actor_meta, indent=2, sort_keys=True).encode("utf-8"),
        )
    return out_path


def load_actor_weights(path: str | Path, target_actor_params: Any) -> Any:
    """Load standalone actor parameters matching target_actor_params PyTree structure."""
    in_path = Path(path)
    meta_path = in_path.with_suffix(in_path.suffix + ".json")
    if meta_path.exists():
        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if "arch_version" in meta_payload and meta_payload["arch_version"] != ARCH_VERSION:
            raise ValueError(
                f"Incompatible actor weights arch_version: expected {ARCH_VERSION}, "
                f"got {meta_payload['arch_version']!r} in {in_path}"
            )
    restored = serialization.from_bytes(target_actor_params, in_path.read_bytes())
    return _cast_to_target_dtypes(restored, target_actor_params)
