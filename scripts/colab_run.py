"""Headless Google Colab Pro launcher using google-colab-cli (`colab run`)."""

from __future__ import annotations

import argparse
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

REPO_URL = "https://github.com/miles2542/kinetix-rl-arena.git"
GPU_CHOICES = ("T4", "L4", "A100", "H100")
TPU_CHOICES = ("V5E1", "V6E1")


def build_remote_script(
    *,
    mode: str = "smoke",
    branch: str | None = None,
    hf_repo: str | None = None,
    max_steps: int | None = None,
    wall_clock_minutes: float = 30.0,
    extra_args: Sequence[str] = (),
    custom_command: str | None = None,
    repo_url: str = REPO_URL,
    env_vars: dict[str, str] | None = None,
) -> str:
    """Generate a self-contained remote Colab runner script with runtime.unassign()."""
    clone_cmd = ["git", "clone", "--depth", "1"]
    if branch:
        clone_cmd.extend(["--branch", branch])
    clone_cmd.extend([repo_url, "/content/kinetix-rl-arena"])
    fetch_branch = branch or "main"

    if custom_command:
        run_block = f"        _run({shlex.split(custom_command)!r}, cwd=repo_dir)"
    else:
        worker_cmd = [
            "python3",
            "-m",
            "kinetix.workers.train_worker",
            "--mode",
            mode,
            "--wall-clock-minutes",
            str(wall_clock_minutes),
        ]
        if hf_repo:
            worker_cmd.extend(["--hf-repo", hf_repo])
        if max_steps is not None:
            worker_cmd.extend(["--max-steps", str(max_steps)])
        worker_cmd.extend(extra_args)
        run_block = f"        _run({worker_cmd!r}, cwd=repo_dir)"

    return f'''"""Auto-generated headless Colab Pro runner for Kinetix RL Arena."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import os
from importlib import metadata, util as importlib_util
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def _installed_jax_pins() -> tuple[str | None, list[str]]:
    pins: list[str] = []
    pre_jax_ver: str | None = None
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name == "jax":
            pre_jax_ver = dist.version
            pins.append(f"jax=={{dist.version}}")
        elif name == "jaxlib" or name.startswith(("libtpu", "jax-cuda", "jax-tpu")):
            pins.append(f"{{name}}=={{dist.version}}")
    return pre_jax_ver, sorted(set(pins))


def _query_jax_version() -> str | None:
    proc = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.__version__)"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _install_deps_preserving_jax(repo_dir: Path) -> None:
    pre_jax_ver, pins = _installed_jax_pins()
    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)

    with tempfile.TemporaryDirectory() as tmp_dir:
        constraints_path = Path(tmp_dir) / "constraints.txt"
        constraints_path.write_text("\\n".join(pins) + ("\\n" if pins else ""), encoding="utf-8")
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
            )

        flax_ok = (
            importlib_util.find_spec("flax") is not None
            and subprocess.run(
                [sys.executable, "-c", "import flax.linen; from flax.core.tracers import current_trace; current_trace()"],
                capture_output=True,
                text=True,
            ).returncode
            == 0
        )
        if not flax_ok:
            try:
                _run(
                    [sys.executable, "-m", "pip", "install", "-q", "-U", *constraint_args, "flax"],
                    cwd=repo_dir,
                )
            except subprocess.CalledProcessError:
                _run(
                    [sys.executable, "-m", "pip", "install", "-q", "-U", "--no-deps", "flax"],
                    cwd=repo_dir,
                )

    if pre_jax_ver is not None:
        post_jax_ver = _query_jax_version()
        if post_jax_ver != pre_jax_ver:
            raise RuntimeError(
                f"Preinstalled JAX version changed from {{pre_jax_ver}} to {{post_jax_ver}}"
            )


def main() -> int:
    repo_dir = Path("/content/kinetix-rl-arena")
    try:
        if not repo_dir.exists():
            _run({clone_cmd!r})
        else:
            _run(["git", "fetch", "origin", {fetch_branch!r}], cwd=repo_dir)
            _run(["git", "checkout", "-B", {fetch_branch!r}, "FETCH_HEAD"], cwd=repo_dir)

        _install_deps_preserving_jax(repo_dir)
        os.environ.update({env_vars or {}!r})
{run_block}
        return 0
    finally:
        try:
            from google.colab import runtime

            runtime.unassign()
        except ImportError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
'''


def generate_session_name() -> str:
    """Return a unique Colab session identifier for this launcher invocation."""
    return f"kinetix-{int(time.time())}-{os.getpid()}"


def build_colab_command(
    script_path: str | Path,
    *,
    gpu: str | None = None,
    tpu: str | None = None,
    high_mem: bool = False,
    timeout: int = 0,
    session_name: str | None = None,
    env_vars: dict[str, str] | None = None,
) -> list[str]:
    """Build the `colab run` CLI command list."""
    if gpu and tpu:
        raise ValueError("Cannot specify both --gpu and --tpu")
    resolved_session = session_name or generate_session_name()
    cmd = ["colab", "run", "--session", resolved_session]
    if gpu:
        cmd.extend(["--gpu", gpu])
    if tpu:
        cmd.extend(["--tpu", tpu])
    if high_mem:
        cmd.append("--high-mem")
    cmd.extend(["--timeout", str(timeout)])
    if env_vars:
        for key in sorted(env_vars):
            cmd.extend(["--env", f"{key}={env_vars[key]}"])
    cmd.append(str(script_path))
    return cmd


def _redact_command(cmd: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    for item in cmd:
        if item.startswith("HF_TOKEN="):
            redacted.append("HF_TOKEN=***")
        else:
            redacted.append(item)
    return redacted


def _resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    try:
        from huggingface_hub import get_token

        hub_token = get_token()
        if hub_token:
            return str(hub_token).strip()
    except Exception:
        pass
    return None


def _cleanup_leaked_sessions(session_name: str) -> None:
    """Best-effort local check to stop only this invocation's Colab session if still active."""
    try:
        res = subprocess.run(
            ["colab", "sessions"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode == 0 and session_name in output:
            subprocess.run(
                ["colab", "stop", "-s", session_name],
                capture_output=True,
                text=True,
                timeout=30,
            )
    except Exception:
        pass


def _is_transient_capacity_error(returncode: int, stderr: str, stdout: str) -> bool:
    if returncode == 0:
        return False
    combined = f"{stdout}\n{stderr}".lower()
    return "503" in combined or "service unavailable" in combined or "capacity" in combined


def _run_streaming(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    lines: list[str] = []
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        return subprocess.CompletedProcess(cmd, proc.wait(), "".join(lines), "")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch headless Kinetix RL Arena jobs on Google Colab Pro."
    )
    accel = parser.add_mutually_exclusive_group()
    accel.add_argument("--gpu", choices=GPU_CHOICES, default=None, help="Colab GPU type.")
    accel.add_argument("--tpu", choices=TPU_CHOICES, default=None, help="Colab TPU type.")
    parser.add_argument("--high-mem", action="store_true", help="Request high-RAM VM.")
    parser.add_argument("--timeout", type=int, default=0, help="Colab CLI timeout (0 = unlimited).")
    parser.add_argument("--branch", type=str, default=None, help="Git branch to clone.")
    parser.add_argument(
        "--mode",
        choices=("specialist", "joint", "exploiter", "eval", "smoke"),
        default="smoke",
        help="Worker mode.",
    )
    parser.add_argument("--hf-repo", type=str, default=None, help="HF Hub artifact repo ID.")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VAL")
    parser.add_argument("--max-steps", type=int, default=None, help="Max PPO update steps.")
    parser.add_argument(
        "--wall-clock-minutes",
        type=float,
        default=30.0,
        help="Worker wall-clock budget in minutes.",
    )
    parser.add_argument(
        "--extra-args",
        type=str,
        default="",
        help="Extra CLI flags forwarded to train_worker.",
    )
    parser.add_argument(
        "--command",
        type=str,
        default=None,
        help="Optional custom shell command to run inside the cloned repo instead of train_worker.",
    )
    parser.add_argument("--retries", type=int, default=3, help="Retries on HTTP 503 capacity errors.")
    parser.add_argument("--dry-run", action="store_true", help="Print redacted command and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    remote_env: dict[str, str] = {}
    for item in args.env:
        name, sep, value = item.partition("=")
        if not sep or not name.isidentifier():
            parser.error("--env requires KEY=VAL with a valid environment variable name")
        remote_env[name] = value

    script_text = build_remote_script(
        mode=args.mode,
        branch=args.branch,
        hf_repo=args.hf_repo,
        max_steps=args.max_steps,
        wall_clock_minutes=args.wall_clock_minutes,
        extra_args=shlex.split(args.extra_args),
        custom_command=args.command,
        env_vars=remote_env,
    )

    env_vars: dict[str, str] = {}
    hf_token = _resolve_hf_token()
    if hf_token:
        env_vars["HF_TOKEN"] = hf_token

    session_name = generate_session_name()
    with tempfile.TemporaryDirectory() as tmp_dir:
        script_path = Path(tmp_dir) / "kinetix_colab_job.py"
        script_path.write_text(script_text, encoding="utf-8")

        cmd = build_colab_command(
            script_path,
            gpu=args.gpu,
            tpu=args.tpu,
            high_mem=args.high_mem,
            timeout=args.timeout,
            session_name=session_name,
            env_vars=env_vars,
        )

        if args.dry_run:
            print("DRY RUN:", " ".join(_redact_command(cmd)))
            return 0

        try:
            for attempt in range(args.retries + 1):
                proc = _run_streaming(cmd)
                if proc.returncode == 0:
                    return 0
                if attempt < args.retries and _is_transient_capacity_error(
                    proc.returncode, proc.stderr or "", proc.stdout or ""
                ):
                    backoff = (2 ** attempt) * 5.0 * random.uniform(0.75, 1.25)
                    print(
                        f"Colab capacity error (attempt {attempt + 1}/{args.retries + 1}); "
                        f"retrying in {backoff:.1f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(backoff)
                    continue
                return proc.returncode
        finally:
            _cleanup_leaked_sessions(session_name)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
