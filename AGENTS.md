# Kinetix RL Arena

Solo deep-RL project where AI agents master asymmetric 4-element isometric 3D combat (Fire, Water, Earth, Air + all 15 loadouts) and compete in leagues. **Spectator-first** (no human play UI); headless accelerator-native simulation/training is strictly decoupled from the 3D viewer via `.kxr` (`KXR1`) binary replays.

## Public Repo Hygiene & Commit Discipline
- **Public GitHub repo:** Never commit private machine paths, usernames, emails, Syncthing IDs, API tokens, `.scratch/` files, or internal agent/phase labels.
- **Commit small, commit regularly:** Make atomic commits per logical sub-milestone rather than single monolithic commits.

## Core Architecture & Non-Negotiable Invariants
- **Static shapes (`1v1 → 2v2+` parity):** Compile-time capacities are fixed at `MAX_FIGHTERS=4`, `MAX_PROJECTILES=32`, `MAX_ZONES=16`, `MAX_PILLARS=16`, `MAX_OBJECTIVES=2`. Mask inactive slots (`1` and `3` in 1v1); never introduce dynamic shapes that trigger XLA recompilation.
- **Single-traced JAX loops:** Use `jax.lax.fori_loop` / `jax.lax.scan` over entity slots inside `kinetix/sim/`; Python `for i in range(4)` unrolling over combat helpers bloats HLO graphs and stalls XLA compilation.
- **Zero-NaN math:** Guard every masked division/norm (`jnp.sqrt(d2 + 1e-8)`), since `jnp.where` evaluates both branches before selecting.
- **TPU v5e-8 FP32 guard (`kinetix/rl/`):** TPU MXUs default matmul precision to `bfloat16`, which destabilizes PPO value regression and GAE. Explicitly configure `jax_default_matmul_precision = "float32"` (or `BF16_BF16_F32`) and keep master weights, Optax states, GAE advantages, and the Critic value head strictly in `float32`.
- **Dual-mode balance:** Support `balance_mode=0` (`competitive`: 15-loadout power-budget parity) and `balance_mode=1` (`unbound_avatar`) via `EnvConfig`, exposing `power_scale` and `max_hp` in observations.
- **Element-flavored core verbs:** `PRIMARY`, `DASH`, and `GUARD_OR_CANCEL` derive distinct mechanical/visual properties branchlessly from `element_mask` (`bool[4]`). `GUARD_OR_CANCEL` during cast startup (`>= 2` ticks) triggers reactive `FEINT_CANCEL`.
- **Byte-exact `KXR1` replay contract:** Python (`kinetix/replay/codec.py`) and TypeScript (`viewer/src/replay/decoder.ts`) share the exact `KXR1` layout (`Zstd` payload, little-endian, `elem_cd_max_pct` in `0..255`). Any schema change requires updating both sides and cross-decoding a real `.kxr` file.

## Where Code Lives
- `kinetix/sim/` — Pure JAX/XLA 20 Hz 2.5D simulator (`types.py`, `config.py`, `arena.py`, `physics.py`, `abilities.py`, `reactions.py`, `obs.py`, `env.py`).
- `kinetix/replay/` — `KXR1` codec (`codec.py`), match-drama scorer (`drama.py`), scripted showcase runner (`showcase.py`).
- `kinetix/rl/` — Flax Linen Entity-Attention + GRU Actor, separate-encoder Privileged CTDE Critic (`networks.py`), JIT recurrent PPO + `jax.shard_map` (`ppo.py`), vectorized rollouts + `.kxr` telemetry bridge (`rollout.py`), cross-platform msgpack checkpoints (`checkpoint.py`).
- `kinetix/workers/` — *(Upcoming)* HBM PFSP/Exploiter League, 15×15 Nash/Elo/entropy evaluator, stateless Kaggle TPU v5e-8 / 2×T4 and Colab Pro headless runners + Hugging Face Hub CAS sync.
- `viewer/` — Standalone React + Vite + TypeScript + Three.js (`WebGPURenderer` + TSL) + WebCodecs (`mediabunny`) isometric 3D spectator app.
- `scripts/kaggle_run.py` — Multi-account Kaggle CLI wrapper loading local `~/.kaggle/access_token.<account>.bak` profiles via `KAGGLE_API_TOKEN`.
- `tests/` — Pytest suite (`test_sim_physics.py`, `test_sim_combat.py`, `test_replay.py`, plus upcoming `test_rl_*.py`).

## Build, Test & Verification Ladder
Match verification depth to the layer you change before claiming done:
- **Python simulator / RL (`uv`):** `uv run pytest` (add property tests, determinism checks, and NaN/gradient checks for sim/RL math).
- **Local 8-chip `jax.shard_map` parity (before touching TPU quota):** Run multi-device sharding/collective tests locally on CPU with `XLA_FLAGS="--xla_force_host_platform_device_count=8"`. On JAX 0.12.1+, pass `check_vma=False` to `jax.shard_map` (sim `fori_loop` carries start from unvarying `empty_tick_events()` constants).
- **RL learning sanity gate:** Verify policy + CTDE critic actually learn (e.g., overfit a deterministic scripted dummy bot with rising win-rate and falling value loss) before launching remote TPU/GPU runs.
- **3D viewer (`pnpm 12`):** Run commands from inside `viewer/` (`Push-Location viewer; pnpm test; pnpm build; Pop-Location`) so `viewer/pnpm-workspace.yaml` applies cleanly. For visual/shader changes, capture and inspect real rendered screenshots (use space-free temp paths and isolated `--user-data-dir` for headless Chrome).
- **Remote compute hygiene:** Always wrap Colab Pro runs in `try ... finally: google.colab.runtime.unassign()`. Keep fixed Kaggle kernel slugs so UI-bound `UserSecretsClient` secrets (`HF_TOKEN`) persist across pushes. Use `HfApi.create_commit(..., parent_commit=tip_sha)` for optimistic CAS on shared league JSONs.

## Context Pointers (Local `.scratch/`, Untracked)
- **Canonical combat, entity, and `KXR1` binary spec** (read before editing sim, RL obs/action interfaces, or replay codec): `.scratch/kinetix-spec-v1.md`
- **Project mission, autonomy boundaries, and phase gates** (read when scoping major milestones): `.scratch/project-brief.md`
- **Local machine hardware, Syncthing laptop paths, Kaggle accounts, and HF/Colab coordinates** (read before dispatching remote jobs or Tier 1 laptop reviews): `.scratch/infra-env.md`
