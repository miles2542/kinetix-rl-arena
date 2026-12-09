"""HBM Coalesced PFSP/Exploiter League Engine and Loadout Curriculum."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.rl.networks import (
    EntityAttentionActor,
    NetworkConfig,
    PrivilegedCTDECritic,
    RLParams,
    sample_action,
)
from kinetix.rl.ppo import PPOConfig, TrainState, _ppo_update_epochs
from kinetix.rl.rollout import (
    step_macro,
    RolloutBatch,
    RolloutCarry,
    Transition,
    _where_batch,
    gather_team_slots,
    scatter_team_slots,
    slots_per_team_from_active_mask,
)
from kinetix.sim.config import MAX_FIGHTERS, EnvConfig, bool4_to_mask_int
from kinetix.sim.env import reset, step
from kinetix.sim.obs import build_actor_observation, build_critic_state, get_action_mask

SLOT_ROLE_SELF_PLAY: int = 0
SLOT_ROLE_PFSP: int = 1
SLOT_ROLE_EXPLOITER: int = 2

_NUM_LOADOUTS: int = 15
_SINGLE_ELEMENT_INDICES: tuple[int, ...] = (0, 1, 3, 7)  # bitmasks {1, 2, 4, 8} - 1


@dataclass(frozen=True)
class LeagueConfig:
    """Configuration for HBM-coalesced PFSP/Exploiter league and loadout sampling."""

    pool_size: int = 16
    pfsp_p: float = 2.0
    self_play_frac: float = 0.25
    pfsp_frac: float = 0.55
    exploiter_frac: float = 0.20
    mode: str = "joint"  # "specialist" | "joint" | "exploiter"
    specialist_mask: int = 1  # 1..15
    specialist_opponent_mode: str = "all_single"  # "mirror" | "all_single" | "all_15"
    inverse_winrate_alpha: float = 0.3
    loadout_subset: str = "all"
    winrate_ema_decay: float = 0.9
    num_blocks: int | None = None  # Active opponent blocks K_active (defaults to pool_size)


@dataclass(frozen=True)
class LeaguePool:
    """Fixed-capacity opponent pool stored as a stacked PyTree for contiguous HBM reads."""

    actor_params: Any  # stacked PyTree with leading axis K
    win_rates: np.ndarray  # float32[K], learner's EMA win rate against each slot
    slot_roles: np.ndarray  # int32[K]
    valid_mask: np.ndarray  # bool[K]
    snapshot_ids: tuple[str, ...]  # length K
    anchor_mask: np.ndarray | None = None  # bool[K], frozen anchor slots never evicted
    slot_steps: np.ndarray | None = None  # int64[K], monotonic insertion order for FIFO eviction


def stack_actor_params(params_list: list[Any], pool_size: int) -> Any:
    """Stack actor parameter PyTrees along axis 0, padding or truncating to pool_size."""
    if not params_list:
        raise ValueError("params_list must not be empty")
    if pool_size <= 0:
        raise ValueError(f"pool_size must be positive, got {pool_size}")
    trimmed = list(params_list[:pool_size])
    while len(trimmed) < pool_size:
        trimmed.append(trimmed[-1])
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *trimmed)


def init_league_pool(
    initial_actor_params: Any,
    pool_size: int = 16,
    *,
    initial_id: str = "init",
    initial_is_anchor: bool = False,
) -> LeaguePool:
    """Initialize a fixed-capacity LeaguePool seeded with initial_actor_params in slot 0."""
    actor_params = stack_actor_params([initial_actor_params], pool_size)
    win_rates = np.full((pool_size,), 0.5, dtype=np.float32)
    slot_roles = np.full((pool_size,), SLOT_ROLE_PFSP, dtype=np.int32)
    valid_mask = np.zeros((pool_size,), dtype=bool)
    valid_mask[0] = True
    anchor_mask = np.zeros((pool_size,), dtype=bool)
    anchor_mask[0] = bool(initial_is_anchor)
    slot_steps = np.zeros((pool_size,), dtype=np.int64)
    slot_steps[0] = 1
    snapshot_ids = tuple([initial_id] + [f"pad_{i}" for i in range(1, pool_size)])
    return LeaguePool(
        actor_params=actor_params,
        win_rates=win_rates,
        slot_roles=slot_roles,
        valid_mask=valid_mask,
        snapshot_ids=snapshot_ids,
        anchor_mask=anchor_mask,
        slot_steps=slot_steps,
    )


def insert_pool_snapshot(
    pool: LeaguePool,
    actor_params: Any,
    snapshot_id: str,
    *,
    role: int = SLOT_ROLE_PFSP,
    is_anchor: bool = False,
    initial_win_rate: float = 0.5,
) -> LeaguePool:
    """Insert actor_params into the first free slot or evict the oldest non-anchor slot."""
    pool_size = int(pool.valid_mask.shape[0])
    anchor_mask = (
        np.array(pool.anchor_mask, dtype=bool, copy=True)
        if pool.anchor_mask is not None
        else np.zeros((pool_size,), dtype=bool)
    )
    slot_steps = (
        np.array(pool.slot_steps, dtype=np.int64, copy=True)
        if pool.slot_steps is not None
        else np.where(pool.valid_mask, np.arange(1, pool_size + 1, dtype=np.int64), 0)
    )

    free_slots = np.flatnonzero(~pool.valid_mask)
    if len(free_slots) > 0:
        idx = int(free_slots[0])
    else:
        replaceable = np.flatnonzero(~anchor_mask)
        if len(replaceable) == 0:
            return pool
        idx = int(replaceable[int(np.argmin(slot_steps[replaceable]))])

    new_actor_params = jax.tree.map(
        lambda pool_leaf, new_leaf: pool_leaf.at[idx].set(
            jnp.asarray(new_leaf, dtype=pool_leaf.dtype)
        ),
        pool.actor_params,
        actor_params,
    )
    new_win_rates = np.array(pool.win_rates, dtype=np.float32, copy=True)
    new_win_rates[idx] = np.float32(initial_win_rate)
    new_slot_roles = np.array(pool.slot_roles, dtype=np.int32, copy=True)
    new_slot_roles[idx] = np.int32(role)
    new_valid_mask = np.array(pool.valid_mask, dtype=bool, copy=True)
    new_valid_mask[idx] = True
    anchor_mask[idx] = bool(is_anchor)
    slot_steps[idx] = int(np.max(slot_steps)) + 1 if pool_size > 0 else 1
    new_ids = list(pool.snapshot_ids)
    new_ids[idx] = snapshot_id

    return LeaguePool(
        actor_params=new_actor_params,
        win_rates=new_win_rates,
        slot_roles=new_slot_roles,
        valid_mask=new_valid_mask,
        snapshot_ids=tuple(new_ids),
        anchor_mask=anchor_mask,
        slot_steps=slot_steps,
    )


def compute_pfsp_probs(
    win_rates: np.ndarray,
    valid_mask: np.ndarray,
    *,
    p: float = 2.0,
    weighting: str = "hard",
) -> np.ndarray:
    """Compute normalized PFSP sampling probabilities over valid opponent slots."""
    valid = np.asarray(valid_mask, dtype=bool)
    if not np.any(valid):
        raise ValueError("valid_mask must have at least one valid slot")

    w = np.clip(np.asarray(win_rates, dtype=np.float64), 0.0, 1.0)
    eps = 1e-6
    if weighting == "hard":
        raw = np.power(1.0 - w, p) + eps
    elif weighting == "variance":
        raw = np.power(w * (1.0 - w), p) + eps
    else:
        raise ValueError(f"Unknown PFSP weighting: {weighting!r}")

    raw = np.where(valid, raw, 0.0)
    total = float(np.sum(raw))
    if total <= 0.0 or not np.isfinite(total):
        probs = valid.astype(np.float64)
        probs /= float(np.sum(probs))
        return probs
    return raw / total


def allocate_opponent_blocks(
    pool: LeaguePool,
    config: LeagueConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate K_active opponent pool slot indices and self-play flags for contiguous env blocks."""
    pool_n = config.pool_size
    if pool.valid_mask.shape[0] != pool_n:
        raise ValueError(
            f"pool size ({pool.valid_mask.shape[0]}) does not match config.pool_size ({pool_n})"
        )
    k = pool_n if config.num_blocks is None else config.num_blocks
    if k < 1:
        raise ValueError(f"num_blocks must be >= 1, got {k}")
    if rng is None:
        rng = np.random.default_rng()

    if config.mode == "exploiter":
        return np.zeros((k,), dtype=np.int32), np.zeros((k,), dtype=bool)

    if config.mode not in ("specialist", "joint"):
        raise ValueError(f"Unknown league mode: {config.mode!r}")

    n_self = max(0, min(k, int(round(config.self_play_frac * k))))
    n_exp = max(0, min(k - n_self, int(round(config.exploiter_frac * k))))
    n_pfsp = k - n_self - n_exp

    block_slot_indices = np.full((k,), -1, dtype=np.int32)
    self_play_mask = np.zeros((k,), dtype=bool)
    self_play_mask[:n_self] = True

    pfsp_valid = pool.valid_mask & (pool.slot_roles != SLOT_ROLE_EXPLOITER)
    if not np.any(pfsp_valid):
        pfsp_valid = pool.valid_mask
    pfsp_probs = compute_pfsp_probs(
        pool.win_rates, pfsp_valid, p=config.pfsp_p, weighting="hard"
    )

    if n_pfsp > 0:
        block_slot_indices[n_self : n_self + n_pfsp] = rng.choice(
            pool_n, size=n_pfsp, replace=True, p=pfsp_probs
        ).astype(np.int32)

    if n_exp > 0:
        exp_valid = pool.valid_mask & (pool.slot_roles == SLOT_ROLE_EXPLOITER)
        if np.any(exp_valid):
            exp_probs = compute_pfsp_probs(
                pool.win_rates, exp_valid, p=config.pfsp_p, weighting="hard"
            )
        else:
            exp_probs = pfsp_probs
        block_slot_indices[n_self + n_pfsp :] = rng.choice(
            pool_n, size=n_exp, replace=True, p=exp_probs
        ).astype(np.int32)

    return block_slot_indices, self_play_mask


def gather_block_opponent_params(
    pool_actor_params: Any,
    block_slot_indices: np.ndarray | jnp.ndarray,
) -> Any:
    """Gather (K, ...) opponent actor PyTree for the K allocated blocks."""
    safe_idx = jnp.maximum(jnp.asarray(block_slot_indices, dtype=jnp.int32), 0)
    return jax.tree.map(lambda leaf: leaf[safe_idx], pool_actor_params)


def update_pool_winrates(
    pool: LeaguePool,
    block_slot_indices: np.ndarray,
    block_wins: np.ndarray,
    block_episodes: np.ndarray,
    *,
    self_play_mask: np.ndarray | None = None,
    ema_decay: float = 0.9,
) -> LeaguePool:
    """Return a new LeaguePool with EMA win rates updated per unique active slot."""
    indices = np.asarray(block_slot_indices, dtype=np.int32)
    wins = np.asarray(block_wins, dtype=np.float64)
    episodes = np.asarray(block_episodes, dtype=np.float64)

    active_blocks = indices >= 0
    if self_play_mask is not None:
        active_blocks = active_blocks & (~np.asarray(self_play_mask, dtype=bool))

    new_win_rates = np.array(pool.win_rates, dtype=np.float32, copy=True)
    for slot_idx in np.unique(indices[active_blocks]):
        slot_mask = active_blocks & (indices == slot_idx)
        ep_sum = float(np.sum(episodes[slot_mask]))
        if ep_sum > 0.0:
            win_sum = float(np.sum(wins[slot_mask]))
            batch_wr = float(np.clip(win_sum / ep_sum, 0.0, 1.0))
            updated = ema_decay * float(new_win_rates[slot_idx]) + (1.0 - ema_decay) * batch_wr
            new_win_rates[slot_idx] = np.float32(updated)

    return LeaguePool(
        actor_params=pool.actor_params,
        win_rates=new_win_rates,
        slot_roles=pool.slot_roles,
        valid_mask=pool.valid_mask,
        snapshot_ids=pool.snapshot_ids,
        anchor_mask=pool.anchor_mask,
        slot_steps=pool.slot_steps,
    )


def update_loadout_winrates(
    loadout_winrates: np.ndarray,
    loadout_wins: np.ndarray,
    loadout_episodes: np.ndarray,
    *,
    ema_decay: float = 0.9,
) -> np.ndarray:
    """Return updated float32[15] EMA win rates for each loadout from completed episodes."""
    new_wr = np.array(loadout_winrates, dtype=np.float32, copy=True)
    wins = np.asarray(loadout_wins, dtype=np.float64)
    eps = np.asarray(loadout_episodes, dtype=np.float64)
    active = eps > 0.0
    if np.any(active):
        batch_wr = np.clip(wins[active] / eps[active], 0.0, 1.0)
        new_wr[active] = (
            ema_decay * new_wr[active].astype(np.float64) + (1.0 - ema_decay) * batch_wr
        ).astype(np.float32)
    return new_wr


def compute_loadout_sampling_probs(
    loadout_winrates: np.ndarray | None = None,
    *,
    mode: str = "joint",
    specialist_mask: int = 1,
    alpha: float = 1.0,
    loadout_subset: str = "all",
) -> jnp.ndarray:
    """Compute float32[15] sampling probabilities over element bitmasks 1..15."""
    if mode == "specialist":
        if not (1 <= specialist_mask <= _NUM_LOADOUTS):
            raise ValueError(f"specialist_mask must be in 1..15, got {specialist_mask}")
        probs = np.zeros((_NUM_LOADOUTS,), dtype=np.float32)
        probs[specialist_mask - 1] = 1.0
        return jnp.asarray(probs, dtype=jnp.float32)

    if mode not in ("joint", "exploiter"):
        raise ValueError(f"Unknown league mode: {mode!r}")

    w = np.full((_NUM_LOADOUTS,), 0.5) if loadout_winrates is None else np.clip(np.asarray(loadout_winrates, dtype=np.float64), 0.05, 0.95)
    if w.shape != (_NUM_LOADOUTS,):
        raise ValueError(f"loadout_winrates must have shape ({_NUM_LOADOUTS},), got {w.shape}")
    raw = np.power(1.0 - w, alpha)
    if loadout_subset not in ("all", "single", "single_dual"):
        raise ValueError(f"Unknown loadout subset: {loadout_subset!r}")
    max_elements = {"all": 4, "single": 1, "single_dual": 2}[loadout_subset]
    raw *= np.array([k.bit_count() <= max_elements for k in range(1, 16)])
    probs = raw / float(np.sum(raw))
    return jnp.asarray(probs, dtype=jnp.float32)


def compute_opponent_loadout_probs(
    config: LeagueConfig,
    loadout_winrates: np.ndarray | None = None,
) -> jnp.ndarray:
    """Compute float32[15] opponent loadout sampling probabilities for the active league mode."""
    if config.mode == "specialist":
        if config.specialist_opponent_mode == "mirror":
            return compute_loadout_sampling_probs(
                mode="specialist", specialist_mask=config.specialist_mask
            )
        if config.specialist_opponent_mode == "all_single":
            probs = np.zeros((_NUM_LOADOUTS,), dtype=np.float32)
            probs[list(_SINGLE_ELEMENT_INDICES)] = 0.25
            return jnp.asarray(probs, dtype=jnp.float32)
        if config.specialist_opponent_mode == "all_15":
            return jnp.full((_NUM_LOADOUTS,), 1.0 / _NUM_LOADOUTS, dtype=jnp.float32)
        raise ValueError(
            f"Unknown specialist_opponent_mode: {config.specialist_opponent_mode!r}"
        )

    return compute_loadout_sampling_probs(
        loadout_winrates,
        mode=config.mode,
        specialist_mask=config.specialist_mask,
        alpha=config.inverse_winrate_alpha,
        loadout_subset=config.loadout_subset,
    )


def sample_league_element_masks(
    rng_key: jnp.ndarray,
    num_envs: int,
    *,
    loadout_probs: jnp.ndarray,
    opponent_loadout_probs: jnp.ndarray | None = None,
    learner_team: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Sample bool[num_envs, MAX_FIGHTERS, 4] loadout masks without shape recompilation."""
    bits = jnp.arange(4, dtype=jnp.int32)[None, None, :]
    l_logits = jnp.where(loadout_probs > 0, jnp.log(jnp.maximum(loadout_probs, jnp.float32(1e-8))), -jnp.inf)

    if opponent_loadout_probs is not None and learner_team is not None:
        k_l, k_o = jax.random.split(rng_key)
        o_logits = jnp.where(opponent_loadout_probs > 0, jnp.log(jnp.maximum(opponent_loadout_probs, jnp.float32(1e-8))), -jnp.inf)
        l_ints = jax.random.categorical(k_l, l_logits, shape=(num_envs, MAX_FIGHTERS)) + 1
        o_ints = jax.random.categorical(k_o, o_logits, shape=(num_envs, MAX_FIGHTERS)) + 1
        slot_teams = jnp.array([0, 0, 1, 1], dtype=jnp.int8)[None, :]
        is_learner = slot_teams == learner_team[:, None]
        ints = jnp.where(is_learner, l_ints, o_ints)
    else:
        ints = jax.random.categorical(rng_key, l_logits, shape=(num_envs, MAX_FIGHTERS)) + 1

    return ((ints[..., None] >> bits) & 1).astype(jnp.bool_)


def reset_switched_blocks(
    carry: RolloutCarry,
    changed_blocks: jnp.ndarray,
    *,
    rng_key: jnp.ndarray,
    env_config: EnvConfig,
    loadout_probs: jnp.ndarray,
    opponent_loadout_probs: jnp.ndarray | None = None,
    active_mask: jnp.ndarray | None = None,
    use_team_symmetry: bool = True,
) -> RolloutCarry:
    """Reset environments and recurrent carries for blocks whose opponent assignment changed."""
    if active_mask is None:
        active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)

    slots_per_team = slots_per_team_from_active_mask(active_mask)
    num_envs = carry.prev_done.shape[0]
    changed_b = jnp.asarray(changed_blocks, dtype=jnp.bool_)
    num_blocks = changed_b.shape[0]
    if num_envs % num_blocks != 0:
        raise ValueError(f"num_envs ({num_envs}) must be divisible by K ({num_blocks})")
    envs_per_slot = num_envs // num_blocks

    changed_env = jnp.repeat(changed_b, envs_per_slot)
    k_rst, k_elem, k_team = jax.random.split(rng_key, 3)

    if use_team_symmetry:
        sampled_team = jax.random.randint(k_team, (num_envs,), 0, 2, dtype=jnp.int8)
        next_learner_team = jnp.where(changed_env, sampled_team, carry.learner_team)
    else:
        next_learner_team = carry.learner_team

    reset_keys = jax.random.split(k_rst, num_envs)
    reset_elem = sample_league_element_masks(
        k_elem,
        num_envs,
        loadout_probs=loadout_probs,
        opponent_loadout_probs=opponent_loadout_probs,
        learner_team=next_learner_team,
    )
    fresh_states = jax.vmap(reset, in_axes=(0, 0, None, None))(
        reset_keys, reset_elem, active_mask, env_config
    )
    next_env_state = _where_batch(changed_env, fresh_states, carry.env_state)

    return RolloutCarry(
        env_state=next_env_state,
        actor_carry=jnp.where(
            changed_env[:, None, None], jnp.zeros_like(carry.actor_carry), carry.actor_carry
        ),
        opp_actor_carry=jnp.where(
            changed_env[:, None, None],
            jnp.zeros_like(carry.opp_actor_carry),
            carry.opp_actor_carry,
        ),
        critic_carry=jnp.where(
            changed_env[:, None], jnp.zeros_like(carry.critic_carry), carry.critic_carry
        ),
        prev_done=jnp.where(changed_env, jnp.bool_(False), carry.prev_done),
        learner_team=next_learner_team,
        rng_key=carry.rng_key,
    )


def reset_switched_blocks_sharded(
    carry: RolloutCarry,
    changed_blocks: jnp.ndarray,
    *,
    rng_key: jnp.ndarray,
    env_config: EnvConfig,
    loadout_probs: jnp.ndarray,
    opponent_loadout_probs: jnp.ndarray | None = None,
    active_mask: jnp.ndarray | None = None,
    use_team_symmetry: bool = True,
) -> RolloutCarry:
    """Reset switched opponent blocks across a device-sharded (num_devices, envs_per_dev, ...) carry."""
    num_devices = carry.prev_done.shape[0]
    dev_keys = jax.random.split(rng_key, num_devices)
    return jax.vmap(
        lambda c, k: reset_switched_blocks(
            c,
            changed_blocks,
            rng_key=k,
            env_config=env_config,
            loadout_probs=loadout_probs,
            opponent_loadout_probs=opponent_loadout_probs,
            active_mask=active_mask,
            use_team_symmetry=use_team_symmetry,
        ),
        in_axes=(0, 0),
    )(carry, dev_keys)


def make_sharded_block_reset(
    mesh: Mesh,
    *,
    env_config: EnvConfig,
    opponent_loadout_probs: jnp.ndarray | None = None,
    active_mask: jnp.ndarray | None = None,
    use_team_symmetry: bool = True,
):
    """Build a JIT-compiled jax.shard_map block-reset function across ('devices',)."""

    def _per_device_reset(
        carry_sharded: RolloutCarry,
        changed_blocks: jnp.ndarray,
        rng_key: jnp.ndarray,
        loadout_probs: jnp.ndarray,
    ) -> RolloutCarry:
        local_carry = jax.tree.map(lambda x: jnp.squeeze(x, axis=0), carry_sharded)
        dev_key = jax.random.fold_in(rng_key, jax.lax.axis_index("devices"))
        reset_carry = reset_switched_blocks(
            local_carry,
            changed_blocks,
            rng_key=dev_key,
            env_config=env_config,
            loadout_probs=loadout_probs,
            opponent_loadout_probs=opponent_loadout_probs,
            active_mask=active_mask,
            use_team_symmetry=use_team_symmetry,
        )
        return jax.tree.map(lambda x: jnp.expand_dims(x, axis=0), reset_carry)

    sharded_fn = jax.shard_map(
        _per_device_reset,
        mesh=mesh,
        in_specs=(P("devices"), P(), P(), P()),
        out_specs=P("devices"),
        check_vma=False,
    )
    return jax.jit(sharded_fn, donate_argnums=(0,), out_shardings=NamedSharding(mesh, P("devices")))


def collect_league_rollout(
    carry: RolloutCarry,
    learner_params: RLParams,
    block_opp_params: Any,
    self_play_mask: jnp.ndarray,
    loadout_probs: jnp.ndarray,
    *,
    rollout_len: int,
    action_repeat: int = 2,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    active_mask: jnp.ndarray | None = None,
    opponent_loadout_probs: jnp.ndarray | None = None,
    use_team_symmetry: bool = True,
) -> tuple[RolloutCarry, RolloutBatch, dict[str, jnp.ndarray]]:
    """Collect a T-step rollout with K HBM-coalesced opponent blocks via jax.vmap."""
    if active_mask is None:
        active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)

    slots_per_team = slots_per_team_from_active_mask(active_mask)
    num_envs = carry.prev_done.shape[0]
    num_blocks = self_play_mask.shape[0]
    if num_envs % num_blocks != 0:
        raise ValueError(f"num_envs ({num_envs}) must be divisible by K ({num_blocks})")
    envs_per_slot = num_envs // num_blocks

    # Replace self-play block slots with live learner actor weights branchlessly
    def _merge_self_play(opp_leaf: jnp.ndarray, learner_leaf: jnp.ndarray) -> jnp.ndarray:
        sp_shape = (num_blocks,) + (1,) * (opp_leaf.ndim - 1)
        sp_b = self_play_mask.astype(jnp.bool_).reshape(sp_shape)
        return jnp.where(sp_b, learner_leaf[None, ...], opp_leaf)

    effective_opp_params = jax.tree.map(_merge_self_play, block_opp_params, learner_params.actor)

    actor = EntityAttentionActor(config=net_config)
    critic = PrivilegedCTDECritic(config=net_config)

    init_a_carry = carry.actor_carry
    init_c_carry = carry.critic_carry

    def _to_blocks(x: jnp.ndarray) -> jnp.ndarray:
        return x.reshape((num_blocks, envs_per_slot) + x.shape[1:])

    def _from_blocks(x: jnp.ndarray) -> jnp.ndarray:
        return x.reshape((num_envs,) + x.shape[2:])

    def _block_opp_step(
        p_k: Any,
        obs_k: Any,
        carry_k: jnp.ndarray,
        prev_done_k: jnp.ndarray,
        amask_k: Any,
        key_k: jnp.ndarray,
    ) -> tuple[Any, jnp.ndarray]:
        out_k = actor.apply(p_k, obs_k, carry_k, prev_done_k)
        act_k, _, _ = sample_action(
            key_k, out_k.logits, amask_k,
            actor=actor, params=p_k, policy_h=out_k.policy_h,
        )
        return act_k, out_k.carry

    def _scan_step(
        scan_carry: tuple[RolloutCarry, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
        _: None,
    ) -> tuple[
        tuple[RolloutCarry, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray], Transition
    ]:
        c, block_wins, block_episodes, loadout_wins, loadout_episodes = scan_carry
        k_act, k_opp, k_rst, k_elem, k_team, k_next = jax.random.split(c.rng_key, 6)

        obs = jax.vmap(build_actor_observation, in_axes=(0, None))(c.env_state, env_config)
        cstate = jax.vmap(build_critic_state, in_axes=(0, None, 0))(c.env_state, env_config, c.learner_team)
        amask = jax.vmap(get_action_mask)(c.env_state)

        prev_done_s = jnp.broadcast_to(c.prev_done[:, None], (num_envs, slots_per_team))
        learner_obs = gather_team_slots(obs, c.learner_team, slots_per_team, slot_axis=1)
        learner_amask = gather_team_slots(amask, c.learner_team, slots_per_team, slot_axis=1)
        learner_a_carry = gather_team_slots(
            c.actor_carry, c.learner_team, slots_per_team, slot_axis=1
        )
        learner_out = actor.apply(
            learner_params.actor, learner_obs, learner_a_carry, prev_done_s
        )
        learner_act_s, learner_lp_s, _ = sample_action(
            k_act, learner_out.logits, learner_amask,
            actor=actor, params=learner_params.actor, policy_h=learner_out.policy_h,
        )

        values, new_critic_carry = critic.apply(
            learner_params.critic, cstate, c.critic_carry, c.prev_done
        )

        # Partition opponent inputs into (K, envs_per_slot, S, ...) for contiguous vmap
        opp_team = jnp.int8(1) - c.learner_team
        opp_obs = gather_team_slots(obs, opp_team, slots_per_team, slot_axis=1)
        opp_amask = gather_team_slots(amask, opp_team, slots_per_team, slot_axis=1)
        opp_carry = gather_team_slots(c.opp_actor_carry, opp_team, slots_per_team, slot_axis=1)

        obs_k = jax.tree.map(_to_blocks, opp_obs)
        opp_carry_k = _to_blocks(opp_carry)
        prev_done_k = _to_blocks(prev_done_s)
        amask_k = jax.tree.map(_to_blocks, opp_amask)
        opp_keys = jax.random.split(k_opp, num_blocks)

        opp_act_k, new_opp_carry_k = jax.vmap(_block_opp_step)(
            effective_opp_params,
            obs_k,
            opp_carry_k,
            prev_done_k,
            amask_k,
            opp_keys,
        )
        opp_act_s = jax.tree.map(_from_blocks, opp_act_k)
        new_opp_carry_s = _from_blocks(new_opp_carry_k)

        action = scatter_team_slots(
            learner_act_s, opp_act_s, c.learner_team, slots_per_team, slot_axis=1
        )
        learner_lp = scatter_team_slots(
            learner_lp_s,
            jnp.zeros_like(learner_lp_s),
            c.learner_team,
            slots_per_team,
            slot_axis=1,
        )
        next_actor_carry = scatter_team_slots(
            learner_out.carry,
            jnp.zeros_like(learner_out.carry),
            c.learner_team,
            slots_per_team,
            slot_axis=1,
        )
        new_opp_carry = scatter_team_slots(
            jnp.zeros_like(new_opp_carry_s),
            new_opp_carry_s,
            c.learner_team,
            slots_per_team,
            slot_axis=1,
        )
        is_learner_slot = c.env_state.fighters.team == c.learner_team[:, None]

        next_state, rewards, done, _info = jax.vmap(
            lambda s, a, cfg: step_macro(s, a, cfg, action_repeat=action_repeat, record_events=False), in_axes=(0, 0, None)
        )(c.env_state, action, env_config)

        slot_alive = c.env_state.fighters.active & c.env_state.fighters.alive
        learner_mask = is_learner_slot & slot_alive

        transition = Transition(
            obs=obs,
            critic_state=cstate,
            action_mask=amask,
            action=action,
            log_prob=learner_lp.astype(jnp.float32),
            values=values.astype(jnp.float32),
            rewards=rewards.astype(jnp.float32),
            done=done,
            prev_done=c.prev_done,
            learner_mask=learner_mask,
            team_id=c.env_state.fighters.team,
            active_mask=c.env_state.fighters.active,
            alive_mask=c.env_state.fighters.alive,
            winner_team=next_state.winner_team,
            learner_team=c.learner_team,
        )

        # Accumulate per-block wins and episode counts
        done_k = done.reshape((num_blocks, envs_per_slot)).astype(jnp.float32)
        win_k = (done & (next_state.winner_team == c.learner_team)).reshape(
            (num_blocks, envs_per_slot)
        ).astype(jnp.float32)
        next_block_wins = block_wins + jnp.sum(win_k, axis=1)
        next_block_episodes = block_episodes + jnp.sum(done_k, axis=1)

        # Accumulate per-loadout (1..15) wins and episode counts for inverse-winrate sampling
        learner_elem = gather_team_slots(
            c.env_state.fighters.element_mask, c.learner_team, slots_per_team, slot_axis=1
        )[:, 0, :]
        loadout_idx = jnp.clip(bool4_to_mask_int(learner_elem) - 1, 0, _NUM_LOADOUTS - 1)
        loadout_oh = jax.nn.one_hot(loadout_idx, _NUM_LOADOUTS, dtype=jnp.float32)
        done_f = done.astype(jnp.float32)
        win_f = (done & (next_state.winner_team == c.learner_team)).astype(jnp.float32)
        next_loadout_wins = loadout_wins + jnp.sum(loadout_oh * win_f[:, None], axis=0)
        next_loadout_episodes = loadout_episodes + jnp.sum(loadout_oh * done_f[:, None], axis=0)

        if use_team_symmetry:
            sampled_team = jax.random.randint(k_team, (num_envs,), 0, 2, dtype=jnp.int8)
            next_learner_team = jnp.where(done, sampled_team, c.learner_team)
        else:
            next_learner_team = c.learner_team

        reset_keys = jax.random.split(k_rst, num_envs)
        reset_elem = sample_league_element_masks(
            k_elem,
            num_envs,
            loadout_probs=loadout_probs,
            opponent_loadout_probs=opponent_loadout_probs,
            learner_team=next_learner_team,
        )
        fresh_states = jax.vmap(reset, in_axes=(0, 0, None, None))(
            reset_keys, reset_elem, active_mask, env_config
        )
        next_env_state = _where_batch(done, fresh_states, next_state)

        next_carry = RolloutCarry(
            env_state=next_env_state,
            actor_carry=next_actor_carry,
            opp_actor_carry=new_opp_carry,
            critic_carry=new_critic_carry,
            prev_done=done,
            learner_team=next_learner_team,
            rng_key=k_next,
        )
        return (
            next_carry,
            next_block_wins,
            next_block_episodes,
            next_loadout_wins,
            next_loadout_episodes,
        ), transition

    init_wins = jnp.zeros((num_blocks,), dtype=jnp.float32)
    init_episodes = jnp.zeros((num_blocks,), dtype=jnp.float32)
    init_loadout_wins = jnp.zeros((_NUM_LOADOUTS,), dtype=jnp.float32)
    init_loadout_episodes = jnp.zeros((_NUM_LOADOUTS,), dtype=jnp.float32)
    (
        final_carry,
        final_wins,
        final_episodes,
        final_loadout_wins,
        final_loadout_episodes,
    ), transitions = jax.lax.scan(
        _scan_step,
        (carry, init_wins, init_episodes, init_loadout_wins, init_loadout_episodes),
        None,
        length=rollout_len,
    )

    last_cstate = jax.vmap(build_critic_state, in_axes=(0, None, 0))(final_carry.env_state, env_config, final_carry.learner_team)
    last_values, _ = critic.apply(
        learner_params.critic,
        last_cstate,
        final_carry.critic_carry,
        final_carry.prev_done,
    )

    batch = RolloutBatch(
        transitions=transitions,
        init_actor_carry=init_a_carry,
        init_critic_carry=init_c_carry,
        last_values=last_values.astype(jnp.float32),
    )
    rollout_metrics = {
        "block_wins": final_wins,
        "block_episodes": final_episodes,
        "loadout_wins": final_loadout_wins,
        "loadout_episodes": final_loadout_episodes,
    }
    return final_carry, batch, rollout_metrics


def make_sharded_league_train_step(
    mesh: Mesh,
    *,
    net_config: NetworkConfig,
    ppo_config: PPOConfig,
    env_config: EnvConfig,
    tx: optax.GradientTransformation,
    active_mask: jnp.ndarray | None = None,
    opponent_loadout_probs: jnp.ndarray | None = None,
):
    """Build a JIT-compiled jax.shard_map league PPO train step across ('devices',)."""
    configure_jax_fp32()
    slots_per_team = slots_per_team_from_active_mask(active_mask)

    def _per_device_step(
        train_state: TrainState,
        rollout_carry_sharded: RolloutCarry,
        block_opp_params: Any,
        self_play_mask: jnp.ndarray,
        loadout_probs: jnp.ndarray,
    ) -> tuple[TrainState, RolloutCarry, dict[str, jnp.ndarray]]:
        local_carry = jax.tree.map(lambda x: jnp.squeeze(x, axis=0), rollout_carry_sharded)

        new_local_carry, batch, rollout_metrics = collect_league_rollout(
            local_carry,
            train_state.params,
            block_opp_params,
            self_play_mask,
            loadout_probs,
            rollout_len=ppo_config.rollout_len,
            action_repeat=ppo_config.action_repeat,
            net_config=net_config,
            env_config=env_config,
            active_mask=active_mask,
            opponent_loadout_probs=opponent_loadout_probs,
            use_team_symmetry=ppo_config.use_team_symmetry,
        )
        k_upd, k_next = jax.random.split(new_local_carry.rng_key)
        new_local_carry = new_local_carry._replace(rng_key=k_next)

        new_ts, metrics = _ppo_update_epochs(
            train_state,
            batch,
            k_upd,
            net_config=net_config,
            ppo_config=ppo_config,
            tx=tx,
            axis_name="devices",
            slots_per_team=slots_per_team,
        )
        metrics["block_wins"] = jax.lax.psum(rollout_metrics["block_wins"], axis_name="devices")
        metrics["block_episodes"] = jax.lax.psum(
            rollout_metrics["block_episodes"], axis_name="devices"
        )
        metrics["loadout_wins"] = jax.lax.psum(
            rollout_metrics["loadout_wins"], axis_name="devices"
        )
        metrics["loadout_episodes"] = jax.lax.psum(
            rollout_metrics["loadout_episodes"], axis_name="devices"
        )
        new_carry_sharded = jax.tree.map(lambda x: jnp.expand_dims(x, axis=0), new_local_carry)
        return new_ts, new_carry_sharded, metrics

    sharded_fn = jax.shard_map(
        _per_device_step,
        mesh=mesh,
        in_specs=(P(), P("devices"), P(), P(), P()),
        out_specs=(P(), P("devices"), P()),
        check_vma=False,
    )
    out_shardings = (
        NamedSharding(mesh, P()),
        NamedSharding(mesh, P("devices")),
        NamedSharding(mesh, P()),
    )
    return jax.jit(sharded_fn, donate_argnums=(0, 1), out_shardings=out_shardings)
