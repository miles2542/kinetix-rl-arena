"""End-to-end JIT Recurrent PPO with TPU FP32 guard and jax.shard_map multi-device sync."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.rl.networks import (
    EntityAttentionActor,
    NetworkConfig,
    PrivilegedCTDECritic,
    RLParams,
    evaluate_actions,
    init_rl_params,
)
from kinetix.rl.rollout import (
    OpponentPolicyFn,
    RolloutBatch,
    RolloutCarry,
    Transition,
    collect_rollout,
    gather_1v1_both_slots,
    gather_team_slots,
    slots_per_team_from_active_mask,
)
from kinetix.sim.config import MAX_FIGHTERS, EnvConfig


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for sequence-chunked Recurrent PPO."""

    num_envs: int = 16
    rollout_len: int = 64
    action_repeat: int = 2
    num_minibatches: int = 4
    num_epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.97
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    move_entropy_weight: float = 0.35
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    lr_decay_steps: int = 0
    lr_end_factor: float = 0.1
    adam_eps: float = 1e-5
    use_team_symmetry: bool = True
    train_both_teams: bool = False


class TrainState(NamedTuple):
    """Master FP32 parameters, Optax optimizer state, and update counter."""

    params: RLParams
    opt_state: optax.OptState
    step: jnp.ndarray  # int32 scalar


def build_optimizer(config: PPOConfig) -> optax.GradientTransformation:
    """Build FP32 gradient-clipped Adam optimizer with optional cosine LR decay."""
    lr_schedule: float | optax.Schedule = config.learning_rate
    if config.lr_decay_steps > 0 and config.lr_end_factor < 1.0:
        lr_schedule = optax.cosine_decay_schedule(
            init_value=config.learning_rate,
            decay_steps=config.lr_decay_steps,
            alpha=config.lr_end_factor,
        )
    return optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(learning_rate=lr_schedule, eps=config.adam_eps),
    )


def create_train_state(
    rng_key: jnp.ndarray,
    net_config: NetworkConfig = NetworkConfig(),
    ppo_config: PPOConfig = PPOConfig(),
) -> tuple[TrainState, optax.GradientTransformation]:
    """Configure JAX FP32 guard and initialize TrainState + Optax optimizer."""
    configure_jax_fp32()
    params = init_rl_params(rng_key, net_config)
    tx = build_optimizer(ppo_config)
    opt_state = tx.init(params)
    state = TrainState(params=params, opt_state=opt_state, step=jnp.int32(0))
    return state, tx


def compute_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    dones: jnp.ndarray,
    last_values: jnp.ndarray,
    gamma: float = 0.995,
    gae_lambda: float = 0.97,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Generalized Advantage Estimation strictly in float32.

    Args:
        rewards: float32[T, ...]
        values: float32[T, ...]
        dones: bool[T, ...] (broadcastable to rewards)
        last_values: float32[...] (matching rewards[0].shape)
    Returns:
        advantages: float32[T, ...]
        returns: float32[T, ...]
    """
    rewards = rewards.astype(jnp.float32)
    values = values.astype(jnp.float32)
    last_values = last_values.astype(jnp.float32)
    dones_f = dones.astype(jnp.float32)
    while dones_f.ndim < rewards.ndim:
        dones_f = dones_f[..., None]

    gamma_f = jnp.float32(gamma)
    lam_f = jnp.float32(gae_lambda)

    def _step(carry, xs):
        next_gae, next_val = carry
        rew_t, val_t, done_t = xs
        nonterminal = jnp.float32(1.0) - done_t
        delta = rew_t + gamma_f * next_val * nonterminal - val_t
        gae = delta + gamma_f * lam_f * nonterminal * next_gae
        return (gae, val_t), gae

    init_gae = jnp.zeros_like(last_values, dtype=jnp.float32)
    _, advantages = jax.lax.scan(
        _step,
        (init_gae, last_values),
        (rewards, values, dones_f),
        reverse=True,
    )
    returns = (advantages + values).astype(jnp.float32)
    return advantages.astype(jnp.float32), returns


def _compute_batch_targets(
    batch: RolloutBatch,
    ppo_config: PPOConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute per-fighter advantages (T, N, 4) and per-team critic returns (T, N, 2)."""
    tr = batch.transitions
    # Team-averaged rewards over living active fighters (T, N, 2) so 1v1 and 2v2 share
    # identical value scale and a 2v2 teammate KO never halves the survivor's critic target.
    living = tr.active_mask & tr.alive_mask
    t0_m = (living & (tr.team_id == 0)).astype(jnp.float32)
    t1_m = (living & (tr.team_id == 1)).astype(jnp.float32)
    r0 = jnp.sum(tr.rewards * t0_m, axis=-1) / jnp.maximum(jnp.sum(t0_m, axis=-1), 1.0)
    r1 = jnp.sum(tr.rewards * t1_m, axis=-1) / jnp.maximum(jnp.sum(t1_m, axis=-1), 1.0)
    team_rewards = jnp.stack([r0, r1], axis=-1).astype(jnp.float32)  # (T, N, 2)

    team_adv, team_returns = compute_gae(
        rewards=team_rewards,
        values=tr.values,
        dones=tr.done,
        last_values=batch.last_values,
        gamma=ppo_config.gamma,
        gae_lambda=ppo_config.gae_lambda,
    )

    # Gather team advantages per fighter slot (T, N, 4) so Actor GAE and Privileged Critic
    # share the exact same living-fighter team return stream in both 1v1 and 2v2.
    slot_team = jnp.clip(tr.team_id.astype(jnp.int32), 0, 1)  # (T, N, 4)
    fighter_adv = jnp.take_along_axis(team_adv, slot_team, axis=-1)  # (T, N, 4)
    return fighter_adv, team_returns


def _ppo_minibatch_loss(
    params: RLParams,
    mb_transitions: Transition,
    mb_init_actor_carry: jnp.ndarray,
    mb_init_critic_carry: jnp.ndarray,
    mb_norm_adv: jnp.ndarray,
    mb_team_returns: jnp.ndarray,
    *,
    net_config: NetworkConfig,
    ppo_config: PPOConfig,
    axis_name: str | None = None,
    slots_per_team: int = 1,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Sequence-preserving recurrent PPO loss over a minibatch of shape (T, M, ...)."""
    actor = EntityAttentionActor(config=net_config)
    critic = PrivilegedCTDECritic(config=net_config)
    seq_len = mb_transitions.prev_done.shape[0]
    mb_size = mb_init_critic_carry.shape[0]

    new_values, _ = critic.apply(
        params.critic,
        mb_transitions.critic_state,
        mb_init_critic_carry,
        mb_transitions.prev_done,
        method=PrivilegedCTDECritic.forward_sequence,
    )

    if not ppo_config.train_both_teams:
        packed_obs = gather_team_slots(
            mb_transitions.obs, mb_transitions.learner_team, slots_per_team, slot_axis=2
        )
        packed_amask = gather_team_slots(
            mb_transitions.action_mask, mb_transitions.learner_team, slots_per_team, slot_axis=2
        )
        packed_act = gather_team_slots(
            mb_transitions.action, mb_transitions.learner_team, slots_per_team, slot_axis=2
        )
        packed_old_lp = gather_team_slots(
            mb_transitions.log_prob, mb_transitions.learner_team, slots_per_team, slot_axis=2
        )
        packed_adv = gather_team_slots(
            mb_norm_adv, mb_transitions.learner_team, slots_per_team, slot_axis=2
        )
        packed_mask = gather_team_slots(
            mb_transitions.learner_mask, mb_transitions.learner_team, slots_per_team, slot_axis=2
        )
        packed_init_a_carry = gather_team_slots(
            mb_init_actor_carry, mb_transitions.learner_team[0], slots_per_team, slot_axis=1
        )
        prev_done_seq = jnp.broadcast_to(
            mb_transitions.prev_done[:, :, None], (seq_len, mb_size, slots_per_team)
        )
    elif slots_per_team == 1:
        packed_obs = gather_1v1_both_slots(mb_transitions.obs, slot_axis=2)
        packed_amask = gather_1v1_both_slots(mb_transitions.action_mask, slot_axis=2)
        packed_act = gather_1v1_both_slots(mb_transitions.action, slot_axis=2)
        packed_old_lp = gather_1v1_both_slots(mb_transitions.log_prob, slot_axis=2)
        packed_adv = gather_1v1_both_slots(mb_norm_adv, slot_axis=2)
        packed_mask = gather_1v1_both_slots(mb_transitions.learner_mask, slot_axis=2)
        packed_init_a_carry = gather_1v1_both_slots(mb_init_actor_carry, slot_axis=1)
        prev_done_seq = jnp.broadcast_to(
            mb_transitions.prev_done[:, :, None], (seq_len, mb_size, 2)
        )
    else:
        packed_obs = mb_transitions.obs
        packed_amask = mb_transitions.action_mask
        packed_act = mb_transitions.action
        packed_old_lp = mb_transitions.log_prob
        packed_adv = mb_norm_adv
        packed_mask = mb_transitions.learner_mask
        packed_init_a_carry = mb_init_actor_carry
        prev_done_seq = jnp.broadcast_to(
            mb_transitions.prev_done[:, :, None], (seq_len, mb_size, MAX_FIGHTERS)
        )

    a_out = actor.apply(
        params.actor,
        packed_obs,
        packed_init_a_carry,
        prev_done_seq,
        action_verb=packed_act.verb,
        method=EntityAttentionActor.forward_sequence,
    )
    new_log_probs, entropies = evaluate_actions(
        a_out.logits, packed_amask, packed_act,
        move_entropy_weight=ppo_config.move_entropy_weight,
    )

    mask_f = packed_mask.astype(jnp.float32)  # (T, M, S)
    local_count = jnp.sum(mask_f)
    if axis_name is not None:
        # Weight actor/entropy terms by global living-learner sample count so pmean(grads)
        # equals the exact global sample mean even when 2v2 alive counts vary across chips.
        global_count = jnp.maximum(jax.lax.psum(local_count, axis_name=axis_name), jnp.float32(1.0))
        num_devices = jax.lax.psum(jnp.float32(1.0), axis_name=axis_name)
        denom = global_count / num_devices
    else:
        denom = jnp.maximum(local_count, jnp.float32(1.0))

    log_ratio = jnp.clip(new_log_probs - packed_old_lp, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)

    pg_loss1 = -packed_adv * ratio
    pg_loss2 = -packed_adv * jnp.clip(
        ratio, 1.0 - ppo_config.clip_eps, 1.0 + ppo_config.clip_eps
    )
    policy_loss = jnp.sum(jnp.maximum(pg_loss1, pg_loss2) * mask_f) / denom
    entropy_mean = jnp.sum(entropies * mask_f) / denom

    # Clipped FP32 Value Loss over per-team values (T, M, 2)
    old_values = mb_transitions.values.astype(jnp.float32)
    new_values = new_values.astype(jnp.float32)
    v_clipped = old_values + jnp.clip(
        new_values - old_values, -ppo_config.vf_clip_eps, ppo_config.vf_clip_eps
    )
    vf_unclipped = (new_values - mb_team_returns) ** 2
    vf_clipped = (v_clipped - mb_team_returns) ** 2
    vf_max = jnp.maximum(vf_unclipped, vf_clipped)
    if ppo_config.train_both_teams:
        value_loss = jnp.float32(0.5) * jnp.mean(vf_max)
    else:
        vf_mask = jax.nn.one_hot(jnp.clip(mb_transitions.learner_team, 0, 1), 2, dtype=jnp.float32)
        value_loss = 0.5 * jnp.sum(vf_max * vf_mask) / jnp.maximum(jnp.sum(vf_mask), 1.0)

    total_loss = (
        policy_loss
        + jnp.float32(ppo_config.vf_coef) * value_loss
        - jnp.float32(ppo_config.ent_coef) * entropy_mean
    ).astype(jnp.float32)

    approx_kl = jnp.sum(((ratio - 1.0) - log_ratio) * mask_f) / denom
    clip_frac = (
        jnp.sum((jnp.abs(ratio - 1.0) > ppo_config.clip_eps).astype(jnp.float32) * mask_f) / denom
    )

    metrics = {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_mean,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
    }
    return total_loss, metrics


def _ppo_update_epochs(
    train_state: TrainState,
    batch: RolloutBatch,
    rng_key: jnp.ndarray,
    *,
    net_config: NetworkConfig,
    ppo_config: PPOConfig,
    tx: optax.GradientTransformation,
    axis_name: str | None = None,
    slots_per_team: int = 1,
) -> tuple[TrainState, dict[str, jnp.ndarray]]:
    """Run num_epochs of sequence-chunked minibatch PPO updates (with optional pmean)."""
    fighter_adv, team_returns = _compute_batch_targets(batch, ppo_config)
    num_envs = batch.init_critic_carry.shape[0]
    num_mb = ppo_config.num_minibatches
    if num_envs % num_mb != 0:
        raise ValueError(f"num_envs ({num_envs}) must be divisible by num_minibatches ({num_mb})")
    mb_size = num_envs // num_mb

    # Global (cross-device when sharded) masked advantage normalization in FP32
    full_mask_f = batch.transitions.learner_mask.astype(jnp.float32)
    adv_sum = jnp.sum(fighter_adv * full_mask_f)
    adv_count = jnp.sum(full_mask_f)
    if axis_name is not None:
        adv_sum = jax.lax.psum(adv_sum, axis_name=axis_name)
        adv_count = jax.lax.psum(adv_count, axis_name=axis_name)
    safe_count = jnp.maximum(adv_count, jnp.float32(1.0))
    adv_mean = adv_sum / safe_count
    adv_sq_sum = jnp.sum(((fighter_adv - adv_mean) ** 2) * full_mask_f)
    if axis_name is not None:
        adv_sq_sum = jax.lax.psum(adv_sq_sum, axis_name=axis_name)
    adv_var = adv_sq_sum / safe_count
    norm_fighter_adv = (fighter_adv - adv_mean) / jnp.sqrt(adv_var + jnp.float32(1e-8))

    # Static FP16 loss scaling prevents backward cotangent underflow on T4 GPUs.
    use_fp16_loss_scale = net_config.compute_dtype == "float16"
    inv_loss_scale = jnp.float32(1.0 / 1024.0)

    def _scaled_minibatch_loss(*args, **kwargs):
        loss, aux = _ppo_minibatch_loss(*args, **kwargs)
        if use_fp16_loss_scale:
            loss = loss * jnp.float32(1024.0)
        return loss, aux

    grad_fn = jax.value_and_grad(_scaled_minibatch_loss, has_aux=True)

    def _epoch_step(carry, epoch_key):
        ts = carry
        perm = jax.random.permutation(epoch_key, num_envs)
        mb_indices = perm.reshape((num_mb, mb_size))

        def _mb_step(ts_inner, idx):
            mb_tr = jax.tree.map(lambda x: x[:, idx], batch.transitions)
            mb_a_c = batch.init_actor_carry[idx]
            mb_c_c = batch.init_critic_carry[idx]
            mb_adv = norm_fighter_adv[:, idx]
            mb_ret = team_returns[:, idx]

            (_, metrics), grads = grad_fn(
                ts_inner.params,
                mb_tr,
                mb_a_c,
                mb_c_c,
                mb_adv,
                mb_ret,
                net_config=net_config,
                ppo_config=ppo_config,
                axis_name=axis_name,
                slots_per_team=slots_per_team,
            )
            if use_fp16_loss_scale:
                grads = jax.tree.map(lambda g: g.astype(jnp.float32) * inv_loss_scale, grads)
            if axis_name is not None:
                grads = jax.lax.pmean(grads, axis_name=axis_name)
                metrics = jax.lax.pmean(metrics, axis_name=axis_name)

            updates, new_opt_state = tx.update(grads, ts_inner.opt_state, ts_inner.params)
            new_params = optax.apply_updates(ts_inner.params, updates)
            new_ts = TrainState(
                params=new_params,
                opt_state=new_opt_state,
                step=ts_inner.step + jnp.int32(1),
            )
            return new_ts, metrics

        ts_out, mb_metrics = jax.lax.scan(_mb_step, ts, mb_indices)
        return ts_out, mb_metrics

    epoch_keys = jax.random.split(rng_key, ppo_config.num_epochs)
    final_ts, all_metrics = jax.lax.scan(_epoch_step, train_state, epoch_keys)
    mean_metrics = jax.tree.map(lambda x: jnp.mean(x).astype(jnp.float32), all_metrics)

    # Append rollout reward and win-rate diagnostics
    tr = batch.transitions
    l_mask = tr.learner_mask.astype(jnp.float32)
    mean_step_rew = jnp.sum(tr.rewards * l_mask) / jnp.maximum(jnp.sum(l_mask), jnp.float32(1.0))
    done_f = tr.done.astype(jnp.float32)
    ep_count = jnp.sum(done_f)
    learner_wins = jnp.sum(done_f * (tr.winner_team == tr.learner_team).astype(jnp.float32))
    win_rate = learner_wins / jnp.maximum(ep_count, jnp.float32(1.0))

    if axis_name is not None:
        mean_step_rew = jax.lax.pmean(mean_step_rew, axis_name=axis_name)
        ep_count = jax.lax.psum(ep_count, axis_name=axis_name)
        learner_wins = jax.lax.psum(learner_wins, axis_name=axis_name)
        win_rate = learner_wins / jnp.maximum(ep_count, jnp.float32(1.0))

    mean_metrics["mean_step_reward"] = mean_step_rew
    mean_metrics["episodes_finished"] = ep_count
    mean_metrics["win_rate"] = win_rate
    return final_ts, mean_metrics


def make_ppo_train_step(
    *,
    net_config: NetworkConfig,
    ppo_config: PPOConfig,
    env_config: EnvConfig,
    tx: optax.GradientTransformation,
    active_mask: jnp.ndarray | None = None,
    fixed_element_masks: jnp.ndarray | None = None,
    loadout_probs: jnp.ndarray | None = None,
    opponent_policy_fn: OpponentPolicyFn | None = None,
):
    """Build a single-device @jax.jit PPO train step taking (train_state, rollout_carry, opponent_params)."""
    configure_jax_fp32()
    slots_per_team = slots_per_team_from_active_mask(active_mask)

    @jax.jit
    def _train_step(
        train_state: TrainState,
        rollout_carry: RolloutCarry,
        opponent_params: Any,
    ) -> tuple[TrainState, RolloutCarry, dict[str, jnp.ndarray]]:
        new_carry, batch = collect_rollout(
            rollout_carry,
            train_state.params,
            opponent_params,
            rollout_len=ppo_config.rollout_len,
            action_repeat=ppo_config.action_repeat,
            net_config=net_config,
            env_config=env_config,
            active_mask=active_mask,
            fixed_element_masks=fixed_element_masks,
            loadout_probs=loadout_probs,
            use_team_symmetry=ppo_config.use_team_symmetry,
            train_both_teams=ppo_config.train_both_teams,
            opponent_policy_fn=opponent_policy_fn,
        )
        k_upd, k_next = jax.random.split(new_carry.rng_key)
        new_carry = new_carry._replace(rng_key=k_next)
        new_ts, metrics = _ppo_update_epochs(
            train_state,
            batch,
            k_upd,
            net_config=net_config,
            ppo_config=ppo_config,
            tx=tx,
            axis_name=None,
            slots_per_team=slots_per_team,
        )
        return new_ts, new_carry, metrics

    return _train_step


def create_device_mesh(devices: list[Any] | None = None) -> Mesh:
    """Create a 1D ('devices',) Mesh over all visible JAX devices (e.g., 8 TPU v5e chips)."""
    devs = jax.devices() if devices is None else list(devices)
    return Mesh(devs, ("devices",))


def replicate_pytree(tree: Any, mesh: Mesh) -> Any:
    """Place a PyTree replicated across all devices in mesh."""
    sharding = NamedSharding(mesh, P())
    return jax.device_put(tree, sharding)


def shard_rollout_carry(carry: RolloutCarry, mesh: Mesh) -> RolloutCarry:
    """Shard a RolloutCarry with leading axis (num_devices, envs_per_device, ...) across mesh."""
    sharding = NamedSharding(mesh, P("devices"))
    return jax.device_put(carry, sharding)


def make_sharded_train_step(
    mesh: Mesh,
    *,
    net_config: NetworkConfig,
    ppo_config: PPOConfig,
    env_config: EnvConfig,
    tx: optax.GradientTransformation,
    active_mask: jnp.ndarray | None = None,
    fixed_element_masks: jnp.ndarray | None = None,
    loadout_probs: jnp.ndarray | None = None,
    opponent_policy_fn: OpponentPolicyFn | None = None,
):
    """Build a JIT-compiled jax.shard_map PPO step with pmean gradient/metric sync across ('devices',).

    Expected sharding:
      - train_state: replicated P()
      - rollout_carry: leading axis (num_devices, envs_per_device, ...) sharded with P("devices")
      - opponent_params: replicated P()
    """
    configure_jax_fp32()
    slots_per_team = slots_per_team_from_active_mask(active_mask)

    def _per_device_step(
        train_state: TrainState,
        rollout_carry_sharded: RolloutCarry,
        opponent_params: Any,
    ) -> tuple[TrainState, RolloutCarry, dict[str, jnp.ndarray]]:
        # Strip the size-1 per-device leading axis inside shard_map
        local_carry = jax.tree.map(lambda x: jnp.squeeze(x, axis=0), rollout_carry_sharded)

        new_local_carry, batch = collect_rollout(
            local_carry,
            train_state.params,
            opponent_params,
            rollout_len=ppo_config.rollout_len,
            action_repeat=ppo_config.action_repeat,
            net_config=net_config,
            env_config=env_config,
            active_mask=active_mask,
            fixed_element_masks=fixed_element_masks,
            loadout_probs=loadout_probs,
            use_team_symmetry=ppo_config.use_team_symmetry,
            train_both_teams=ppo_config.train_both_teams,
            opponent_policy_fn=opponent_policy_fn,
        )
        k_upd, k_next = jax.random.split(new_local_carry.rng_key)
        new_local_carry = new_local_carry._replace(rng_key=k_next)

        # Keep epoch shuffle keys synchronized per-device (distinct per-device keys are fine since grads are pmeaned)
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
        new_carry_sharded = jax.tree.map(lambda x: jnp.expand_dims(x, axis=0), new_local_carry)
        return new_ts, new_carry_sharded, metrics

    sharded_fn = jax.shard_map(
        _per_device_step,
        mesh=mesh,
        in_specs=(P(), P("devices"), P()),
        out_specs=(P(), P("devices"), P()),
        check_vma=False,
    )
    return jax.jit(sharded_fn, donate_argnums=(0, 1))
