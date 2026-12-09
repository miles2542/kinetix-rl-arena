"""Fixed-slug Kaggle GPU (2xT4) headless worker runner for Kinetix RL Arena."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
from importlib import metadata, util as importlib_util
from pathlib import Path

REPO_URL = "https://github.com/miles2542/kinetix-rl-arena.git"
REPO_DIR = Path("/kaggle/working/kinetix-rl-arena")
DEFAULT_WALL_CLOCK_MINS = "660"


def _load_hf_token() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _installed_jax_pins() -> tuple[str | None, list[str]]:
    pins: list[str] = []
    pre_jax_ver: str | None = None
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name == "jax":
            pre_jax_ver = dist.version
            pins.append(f"jax=={dist.version}")
        elif name == "jaxlib" or name.startswith(("libtpu", "jax-cuda", "jax-tpu")):
            pins.append(f"{name}=={dist.version}")
    return pre_jax_ver, sorted(set(pins))


def _query_jax_version(env: dict[str, str] | None = None) -> str | None:
    proc = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.__version__)"],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _install_deps_preserving_jax(repo_dir: Path, env: dict[str, str]) -> None:
    pre_jax_ver, pins = _installed_jax_pins()
    _run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."],
        cwd=repo_dir,
        env=env,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        constraints_path = Path(tmp_dir) / "constraints.txt"
        constraints_path.write_text("\n".join(pins) + ("\n" if pins else ""), encoding="utf-8")
        constraint_args = ["-c", str(constraints_path)] if pins else []

        lightweight = [
            pkg
            for mod, pkg in (
                ("zstandard", "zstandard"),
                ("huggingface_hub", "huggingface-hub"),
                ("optax", "optax"),
            )
            if importlib_util.find_spec(mod) is None
        ]
        if lightweight:
            _run(
                [sys.executable, "-m", "pip", "install", "-q", *constraint_args, *lightweight],
                cwd=repo_dir,
                env=env,
            )

        flax_ok = (
            importlib_util.find_spec("flax") is not None
            and subprocess.run(
                [sys.executable, "-c", "import flax.linen; from flax.core.tracers import current_trace; current_trace()"],
                capture_output=True, text=True, env=env,
            ).returncode == 0
        )
        if not flax_ok:
            try:
                _run(
                    [sys.executable, "-m", "pip", "install", "-q", "-U", *constraint_args, "flax"],
                    cwd=repo_dir,
                    env=env,
                )
            except subprocess.CalledProcessError:
                _run(
                    [sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "flax"],
                    cwd=repo_dir,
                    env=env,
                )

    if pre_jax_ver is not None:
        post_jax_ver = _query_jax_version(env=env)
        if post_jax_ver != pre_jax_ver:
            raise RuntimeError(
                f"Preinstalled JAX version changed from {pre_jax_ver} to {post_jax_ver}"
            )


def main() -> int:
    env = os.environ.copy()
    hf_token = _load_hf_token()
    if hf_token:
        env["HF_TOKEN"] = hf_token

    branch = env.get("KINETIX_BRANCH", "").strip()
    if not REPO_DIR.exists():
        clone_cmd = ["git", "clone", "--depth", "1"]
        if branch:
            clone_cmd.extend(["--branch", branch])
        clone_cmd.extend([REPO_URL, str(REPO_DIR)])
        _run(clone_cmd, env=env)
    else:
        target_branch = branch or "main"
        _run(["git", "fetch", "origin", target_branch], cwd=REPO_DIR, env=env)
        _run(["git", "checkout", "-B", target_branch, "FETCH_HEAD"], cwd=REPO_DIR, env=env)

    _install_deps_preserving_jax(REPO_DIR, env)

    mode = env.get("KINETIX_MODE", "specialist").strip() or "specialist"
    wall_clock = env.get("KINETIX_WALL_CLOCK_MINUTES", DEFAULT_WALL_CLOCK_MINS).strip()
    hf_repo = env.get("KINETIX_HF_REPO", "").strip() or "local:///kaggle/working/kinetix_registry"
    extra_args = shlex.split(env.get("KINETIX_EXTRA_ARGS", ""))

    worker_cmd = [
        sys.executable,
        "-m",
        "kinetix.workers.train_worker",
        "--mode",
        mode,
        "--wall-clock-minutes",
        wall_clock,
        "--work-dir",
        "/kaggle/working/output",
    ]
    if hf_repo:
        worker_cmd.extend(["--hf-repo", hf_repo])
    worker_cmd.extend(extra_args)

    _run(worker_cmd, cwd=REPO_DIR, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
