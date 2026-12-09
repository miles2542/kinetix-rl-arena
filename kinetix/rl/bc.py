"""Pure-JAX behavioral cloning warm-start against a scripted opponent."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax

from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.rl.networks import (
    EntityAttentionActor,
    NetworkConfig,
    evaluate_actions,
    init_actor_carry,
    mask_logits,
    sample_action,
)
from kinetix.rl.rollout import (
    _where_batch,
    step_macro,
    dummy_bot_action,
    OpponentPolicyFn,
    gather_1v1_both_slots,
    scatter_1v1_both_slots,
)
from kinetix.sim.config import MAX_FIGHTERS, EnvConfig
from kinetix.sim.env import reset, step
from kinetix.sim.obs import build_actor_observation, get_action_mask


def _sample_elem_masks_from_probs(
    rng_key: jnp.ndarray,
    num_envs: int,
    loadout_probs: jnp.ndarray,
) -> jnp.ndarray:
    """Sample bool[num_envs, MAX_FIGHTERS, 4] loadout masks from float32[15] probabilities."""
    bits = jnp.arange(4, dtype=jnp.int32)[None, None, :]
    logits = jnp.where(loadout_probs > 0, jnp.log(jnp.maximum(loadout_probs.astype(jnp.float32), jnp.float32(1e-8))), -jnp.inf)
    ints = jax.random.categorical(rng_key, logits, shape=(num_envs, MAX_FIGHTERS)) + 1
    return ((ints[..., None] >> bits) & 1).astype(jnp.bool_)


def bc_warmstart_actor(
    actor_params: Any,
    rng_key: jnp.ndarray,
    *,
    net_config: NetworkConfig,
    env_config: EnvConfig,
    loadout_probs: jnp.ndarray,
    num_steps: int = 200,
    batch_envs: int = 64,
    rollout_len: int = 16,
    action_repeat: int = 2,
    lr: float = 1e-3,
    bot_fn: OpponentPolicyFn = dummy_bot_action,
) -> tuple[Any, dict[str, Any]]:
    """Warm-start actor_params via JIT-compiled DAgger-style BC against bot_fn."""
    if num_steps <= 0:
        return actor_params, {
            "bc_loss": 0.0,
            "move_acc": 0.0,
            "aim_acc": 0.0,
            "verb_acc": 0.0,
            "zero_nan_ok": True,
        }

    configure_jax_fp32()
    actor = EntityAttentionActor(config=net_config)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(learning_rate=lr),
    )
    use_fp16_loss_scale = net_config.compute_dtype == "float16"
    inv_loss_scale = jnp.float32(1.0 / 1024.0)
    active_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)
    use_actor_env = jnp.arange(batch_envs) >= (batch_envs // 2)
    loadout_probs_arr = jnp.asarray(loadout_probs, dtype=jnp.float32)

    @jax.jit
    def _run_bc(
        init_params: Any,
        key: jnp.ndarray,
        probs: jnp.ndarray,
    ) -> tuple[Any, dict[str, jnp.ndarray]]:
        k_env, k_elem, k_scan = jax.random.split(key, 3)
        env_keys = jax.random.split(k_env, batch_envs)
        elem_masks = _sample_elem_masks_from_probs(k_elem, batch_envs, probs)
        init_env_state = jax.vmap(reset, in_axes=(0, 0, None, None))(
            env_keys, elem_masks, active_mask, env_config
        )
        init_carry = init_actor_carry((batch_envs, 2), net_config)
        init_done = jnp.zeros((batch_envs,), dtype=jnp.bool_)
        init_opt_state = tx.init(init_params)

        def _bc_loss_fn(
            params: Any,
            obs_seq: Any,
            amask_seq: Any,
            dummy_act_seq: Any,
            prev_done_seq: jnp.ndarray,
            alive_seq: jnp.ndarray,
            chunk_init_carry: jnp.ndarray,
        ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
            a_out = actor.apply(
                params,
                obs_seq,
                chunk_init_carry,
                prev_done_seq,
                action_verb=dummy_act_seq.verb,
                method=EntityAttentionActor.forward_sequence,
            )
            log_probs, _ = evaluate_actions(a_out.logits, amask_seq, dummy_act_seq)
            mask_f = alive_seq.astype(jnp.float32)
            denom = jnp.maximum(jnp.sum(mask_f), jnp.float32(1.0))
            bc_loss = (-jnp.sum(log_probs * mask_f) / denom).astype(jnp.float32)

            move_pred = jnp.argmax(mask_logits(a_out.logits.move, amask_seq.move), axis=-1)
            aim_pred = jnp.argmax(mask_logits(a_out.logits.aim, amask_seq.aim), axis=-1)
            verb_pred = jnp.argmax(mask_logits(a_out.logits.verb, amask_seq.verb), axis=-1)
            move_acc = jnp.sum((move_pred == dummy_act_seq.move).astype(jnp.float32) * mask_f) / denom
            aim_acc = jnp.sum((aim_pred == dummy_act_seq.aim).astype(jnp.float32) * mask_f) / denom
            verb_acc = jnp.sum((verb_pred == dummy_act_seq.verb).astype(jnp.float32) * mask_f) / denom

            scaled_loss = bc_loss * jnp.float32(1024.0) if use_fp16_loss_scale else bc_loss
            return scaled_loss, {
                "bc_loss": bc_loss,
                "move_acc": move_acc,
                "aim_acc": aim_acc,
                "verb_acc": verb_acc,
            }

        grad_fn = jax.value_and_grad(_bc_loss_fn, has_aux=True)

        def _outer_step(carry, _):
            params, opt_state, env_state, actor_carry, prev_done, step_key = carry
            chunk_init_carry = actor_carry

            def _rollout_tick(r_carry, _):
                e_state, a_carry, p_done, r_key = r_carry
                k_dum, k_act, k_rst, k_el, k_next = jax.random.split(r_key, 5)

                obs = jax.vmap(build_actor_observation, in_axes=(0, None))(e_state, env_config)
                amask = jax.vmap(get_action_mask)(e_state)
                obs_2 = gather_1v1_both_slots(obs, slot_axis=1)
                amask_2 = gather_1v1_both_slots(amask, slot_axis=1)
                prev_done_2 = jnp.broadcast_to(p_done[:, None], (batch_envs, 2))
                alive_2 = gather_1v1_both_slots(
                    e_state.fighters.active & e_state.fighters.alive, slot_axis=1
                )

                dummy_keys = jax.random.split(k_dum, batch_envs)
                dummy_act = jax.vmap(bot_fn)(e_state, amask, dummy_keys)
                dummy_act_2 = gather_1v1_both_slots(dummy_act, slot_axis=1)

                a_out = actor.apply(params, obs_2, a_carry, prev_done_2)
                actor_act_2, _, _ = sample_action(
                    k_act, a_out.logits, amask_2,
                    actor=actor, params=params, policy_h=a_out.policy_h,
                )
                actor_act = scatter_1v1_both_slots(actor_act_2, slot_axis=1)
                step_act = _where_batch(use_actor_env, actor_act, dummy_act)

                next_e_state, _, done, _ = jax.vmap(
                    lambda es, act: step_macro(es, act, env_config, action_repeat=action_repeat, record_events=False)
                )(e_state, step_act)
                rst_keys = jax.random.split(k_rst, batch_envs)
                rst_elem = _sample_elem_masks_from_probs(k_el, batch_envs, probs)
                fresh_e_state = jax.vmap(reset, in_axes=(0, 0, None, None))(
                    rst_keys, rst_elem, active_mask, env_config
                )
                final_e_state = _where_batch(done, fresh_e_state, next_e_state)

                next_r_carry = (final_e_state, a_out.carry, done, k_next)
                tr = (obs_2, amask_2, dummy_act_2, prev_done_2, alive_2)
                return next_r_carry, tr

            (next_env_state, next_actor_carry, next_prev_done, next_key), tr_seq = jax.lax.scan(
                _rollout_tick,
                (env_state, actor_carry, prev_done, step_key),
                None,
                length=rollout_len,
            )
            obs_seq, amask_seq, dummy_act_seq, prev_done_seq, alive_seq = tr_seq

            (_, step_metrics), grads = grad_fn(
                params,
                obs_seq,
                amask_seq,
                dummy_act_seq,
                prev_done_seq,
                alive_seq,
                chunk_init_carry,
            )
            if use_fp16_loss_scale:
                grads = jax.tree.map(lambda g: g.astype(jnp.float32) * inv_loss_scale, grads)
            updates, new_opt_state = tx.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            return (
                new_params,
                new_opt_state,
                next_env_state,
                next_actor_carry,
                next_prev_done,
                next_key,
            ), step_metrics

        init_outer = (
            init_params,
            init_opt_state,
            init_env_state,
            init_carry,
            init_done,
            k_scan,
        )
        (final_params, _, _, _, _, _), all_metrics = jax.lax.scan(
            _outer_step, init_outer, None, length=num_steps
        )
        params_finite = jax.tree_util.tree_reduce(
            lambda acc, x: acc & jnp.all(jnp.isfinite(x)),
            final_params,
            jnp.bool_(True),
        )
        metrics_finite = jax.tree_util.tree_reduce(
            lambda acc, x: acc & jnp.all(jnp.isfinite(x)),
            all_metrics,
            jnp.bool_(True),
        )
        last_metrics = {
            "bc_loss": all_metrics["bc_loss"][-1],
            "move_acc": all_metrics["move_acc"][-1],
            "aim_acc": all_metrics["aim_acc"][-1],
            "verb_acc": all_metrics["verb_acc"][-1],
            "zero_nan_ok": params_finite & metrics_finite,
        }
        return final_params, last_metrics

    new_params, raw_metrics = _run_bc(actor_params, rng_key, loadout_probs_arr)
    host_m = jax.device_get(raw_metrics)
    return new_params, {
        "bc_loss": float(host_m["bc_loss"]),
        "move_acc": float(host_m["move_acc"]),
        "aim_acc": float(host_m["aim_acc"]),
        "verb_acc": float(host_m["verb_acc"]),
        "zero_nan_ok": bool(host_m["zero_nan_ok"]),
    }
