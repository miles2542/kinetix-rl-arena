"""Thin multi-account Kaggle CLI wrapper using ~/.kaggle/access_token.<account>.bak.

Usage:
    python scripts/kaggle_run.py --list-accounts
    python scripts/kaggle_run.py -a miles kernels status miles2542/kinetix-tpu-worker
    python scripts/kaggle_run.py -a nguynmai2611 kernels push -p workers/kaggle_tpu
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

KAGGLE_DIR = Path.home() / ".kaggle"


def discover_accounts() -> dict[str, Path]:
    accounts: dict[str, Path] = {}
    if not KAGGLE_DIR.exists():
        return accounts
    for p in sorted(KAGGLE_DIR.glob("access_token.*.bak")):
        name = p.name.removeprefix("access_token.").removesuffix(".bak")
        if name:
            accounts[name] = p
    return accounts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Kaggle CLI commands against a named local token profile."
    )
    parser.add_argument(
        "-a",
        "--account",
        help="Account profile name (matches ~/.kaggle/access_token.<account>.bak)",
    )
    parser.add_argument(
        "--list-accounts",
        action="store_true",
        help="List available local Kaggle account profiles and exit.",
    )
    args, kaggle_args = parser.parse_known_args(argv)

    accounts = discover_accounts()
    if args.list_accounts:
        if not accounts:
            print(f"No access_token.*.bak profiles found in {KAGGLE_DIR}")
            return 1
        for name, path in accounts.items():
            print(f"{name}\t{path}")
        return 0

    if not args.account:
        parser.error("--account (-a) is required unless --list-accounts is set")
    if args.account not in accounts:
        available = ", ".join(accounts) or "<none>"
        parser.error(f"Unknown account '{args.account}'. Available: {available}")
    if not kaggle_args:
        parser.error("Provide Kaggle CLI arguments after --account (e.g. kernels list --mine)")

    token = accounts[args.account].read_text(encoding="utf-8").strip()
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    proc = subprocess.run(["kaggle", *kaggle_args], env=env)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
