"""Entity-Attention + GRU Actor and Separate-Encoder Privileged CTDE Critic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.sim.abilities import VERB_IS_GROUND_TARGETED
from kinetix.sim.config import (
    MAX_FIGHTERS,
    MAX_PILLARS,
    MAX_PROJECTILES,
    MAX_ZONES,
    NUM_AIM,
    NUM_MOVE,
    NUM_RANGE_TIERS,
    NUM_VERBS,
)
from kinetix.sim.types import Action, ActionMask, ActorObservation, CriticState

MASK_FILL_VALUE: float = -1e9
KXR_ATTN_NONE_ID: int = 255
KXR_ATTN_SHRINE_ID: int = 68  # 0..3 fighters, 4..35 proj, 36..51 zones, 52..67 pillars, 68 shrine

_COMPUTE_DTYPES: dict[str, jnp.dtype] = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
}


def _resolve_compute_dtype(name: str) -> jnp.dtype:
    """Resolve a compute dtype name to a JAX dtype, rejecting unsupported values."""
    if name not in _COMPUTE_DTYPES:
        raise ValueError(
            f"Unsupported compute_dtype {name!r}; expected one of {tuple(_COMPUTE_DTYPES)}"
        )
    return _COMPUTE_DTYPES[name]


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture widths and compute precision for Actor and Privileged CTDE Critic."""

    d_model: int = 128
    num_heads: int = 4
    num_attn_layers: int = 2
    gru_hidden: int = 192
    ffn_mult: int = 2
    compute_dtype: str = "float32"


class RLParams(NamedTuple):
    """Disjoint parameter PyTrees for Actor and Privileged CTDE Critic."""

    actor: Any
    critic: Any


class PolicyLogits(NamedTuple):
    """Unmasked factorized policy head logits."""

    move: jnp.ndarray  # float32[..., 9]
    aim: jnp.ndarray  # float32[..., 64]
    verb: jnp.ndarray  # float32[..., 16]
    range_tier: jnp.ndarray  # float32[..., 4]


class ActorOutput(NamedTuple):
    """Outputs of EntityAttentionActor including zero-cost KXR1 attention telemetry."""

    logits: PolicyLogits
    carry: jnp.ndarray  # float32[..., gru_hidden]
    top4_entity_ids: jnp.ndarray  # uint8[..., 4]
    top4_attention_weights: jnp.ndarray  # float32[..., 4]


def _ortho(scale: float) -> nn.initializers.Initializer:
    return nn.initializers.orthogonal(scale=scale)


class _EntityMLP(nn.Module):
    """Two-layer type-specific entity encoder."""

    d_model: int
    compute_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = nn.Dense(
            self.d_model,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(math.sqrt(2.0)),
        )(x.astype(self.compute_dtype)).astype(jnp.float32)
        h = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32)(h)
        h = nn.silu(h)
        h = nn.Dense(
            self.d_model,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
        )(h.astype(self.compute_dtype)).astype(jnp.float32)
        return nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32)(h)


class _QueryCrossAttentionBlock(nn.Module):
    """Pre-LN Query Cross-Attention block with -1e9 key masking and FP32 attention math."""

    d_model: int
    num_heads: int
    ffn_mult: int = 2
    compute_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        query: jnp.ndarray,
        memory: jnp.ndarray,
        memory_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply masked cross-attention from query to memory and FFN on query only.

        Args:
            query: float32[..., 1, d_model]
            memory: float32[..., L, d_model]
            memory_mask: bool[..., L] (index 0 is always valid anchor)
        Returns:
            updated_query: float32[..., 1, d_model]
            attn_weights: float32[..., num_heads, 1, L]
        """
        assert self.d_model % self.num_heads == 0, "d_model must be divisible by num_heads"
        head_dim = self.d_model // self.num_heads

        q_in = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="query_ln")(query)
        m_in = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="memory_ln")(memory)

        q = nn.Dense(
            self.d_model,
            use_bias=False,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
            name="q_proj",
        )(q_in.astype(self.compute_dtype)).astype(jnp.float32)
        k = nn.Dense(
            self.d_model,
            use_bias=False,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
            name="k_proj",
        )(m_in.astype(self.compute_dtype)).astype(jnp.float32)
        v = nn.Dense(
            self.d_model,
            use_bias=False,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
            name="v_proj",
        )(m_in.astype(self.compute_dtype)).astype(jnp.float32)

        batch_shape = query.shape[:-2]
        mem_len = memory.shape[-2]
        q = jnp.swapaxes(q.reshape(*batch_shape, 1, self.num_heads, head_dim), -3, -2)
        k = jnp.swapaxes(k.reshape(*batch_shape, mem_len, self.num_heads, head_dim), -3, -2)
        v = jnp.swapaxes(v.reshape(*batch_shape, mem_len, self.num_heads, head_dim), -3, -2)

        # Attention dot-product, scaling, -1e9 masking, and softmax strictly in FP32
        scale = jnp.float32(1.0 / math.sqrt(float(head_dim)))
        scores = jnp.einsum("...hqd,...hkd->...hqk", q, k) * scale

        # Mask inactive key tokens with -1e9; guard against degenerate all-False rows
        any_valid = jnp.any(memory_mask, axis=-1, keepdims=True)
        safe_mask = jnp.where(
            any_valid,
            memory_mask,
            jnp.eye(1, mem_len, dtype=jnp.bool_),
        )
        key_mask = safe_mask[..., None, None, :]  # (..., 1, 1, L)
        masked_scores = jnp.where(key_mask, scores, jnp.float32(MASK_FILL_VALUE))
        attn_weights = jax.nn.softmax(masked_scores, axis=-1)
        attn_weights = jnp.where(key_mask, attn_weights, jnp.float32(0.0))

        attn_out = jnp.einsum("...hqk,...hkd->...hqd", attn_weights, v)
        attn_out = jnp.swapaxes(attn_out, -3, -2).reshape(*batch_shape, 1, self.d_model)
        attn_out = nn.Dense(
            self.d_model,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
            name="out_proj",
        )(attn_out.astype(self.compute_dtype)).astype(jnp.float32)

        x = query.astype(jnp.float32) + attn_out
        ff_in = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="ffn_ln")(x)
        ff = nn.Dense(
            self.d_model * self.ffn_mult,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(math.sqrt(2.0)),
            name="ffn_in",
        )(ff_in.astype(self.compute_dtype)).astype(jnp.float32)
        ff = nn.silu(ff)
        ff = nn.Dense(
            self.d_model,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
            name="ffn_out",
        )(ff.astype(self.compute_dtype)).astype(jnp.float32)
        return (x + ff).astype(jnp.float32), attn_weights.astype(jnp.float32)


class EntityAttentionActor(nn.Module):
    """Egocentric Entity-Attention + GRU Actor with factorized heads and KXR1 telemetry."""

    config: NetworkConfig = NetworkConfig()

    def setup(self) -> None:
        cfg = self.config
        cdtype = _resolve_compute_dtype(cfg.compute_dtype)

        self.type_emb = self.param(
            "entity_type_emb",
            nn.initializers.normal(stddev=0.02),
            (6, cfg.d_model),
            jnp.float32,
        )
        self.self_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="self_enc")
        self.fighter_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="fighter_enc")
        self.proj_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="proj_enc")
        self.zone_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="zone_enc")
        self.pillar_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="pillar_enc")
        self.global_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="global_enc")

        self.attn_layers = [
            _QueryCrossAttentionBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                ffn_mult=cfg.ffn_mult,
                compute_dtype=cdtype,
                name=f"attn_layer_{layer_idx}",
            )
            for layer_idx in range(cfg.num_attn_layers)
        ]
        self.self_readout_ln = nn.LayerNorm(
            dtype=jnp.float32, param_dtype=jnp.float32, name="self_readout_ln"
        )
        self.actor_gru = nn.GRUCell(
            features=cfg.gru_hidden,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            name="actor_gru",
        )
        self.policy_trunk = nn.Dense(
            cfg.d_model,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(math.sqrt(2.0)),
            name="policy_trunk",
        )
        self.head_move = nn.Dense(
            NUM_MOVE,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(0.01),
            name="head_move",
        )
        self.head_aim = nn.Dense(
            NUM_AIM,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(0.01),
            name="head_aim",
        )
        self.head_verb = nn.Dense(
            NUM_VERBS,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(0.01),
            name="head_verb",
        )
        self.head_range_tier = nn.Dense(
            NUM_RANGE_TIERS,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(0.01),
            name="head_range_tier",
        )

    def _encode(
        self,
        obs: ActorObservation,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        batch_shape = obs.self_features.shape[:-1]

        self_tok = self.self_enc(obs.self_features)[..., None, :] + self.type_emb[0]
        fighter_toks = self.fighter_enc(obs.fighter_tokens) + self.type_emb[1]
        proj_toks = self.proj_enc(obs.projectile_tokens) + self.type_emb[2]
        zone_toks = self.zone_enc(obs.zone_tokens) + self.type_emb[3]
        pillar_toks = self.pillar_enc(obs.pillar_tokens) + self.type_emb[4]
        global_tok = self.global_enc(obs.global_features)[..., None, :] + self.type_emb[5]

        # Entity token order matches KXR1 telemetry IDs:
        #   0..3 fighters, 4..35 projectiles, 36..51 zones, 52..67 pillars, 68 shrine/global
        memory = jnp.concatenate(
            [self_tok, fighter_toks, proj_toks, zone_toks, pillar_toks, global_tok],
            axis=-2,
        )  # (*B, 70, d_model)

        ones = jnp.ones((*batch_shape, 1), dtype=jnp.bool_)
        entity_mask = jnp.concatenate(
            [
                obs.fighter_mask.astype(jnp.bool_),
                obs.projectile_mask.astype(jnp.bool_),
                obs.zone_mask.astype(jnp.bool_),
                obs.pillar_mask.astype(jnp.bool_),
                ones,
            ],
            axis=-1,
        )  # (*B, 69)
        full_mask = jnp.concatenate([ones, entity_mask], axis=-1)  # (*B, 70)

        # Zero inactive tokens before attention
        memory = jnp.where(full_mask[..., None], memory, jnp.float32(0.0))

        query = self_tok  # (*B, 1, d_model)
        last_attn = None
        for attn_layer in self.attn_layers:
            query, last_attn = attn_layer(query, memory, full_mask)

        assert last_attn is not None
        # Zero-cost KXR1 attention telemetry: mean over heads from self query (idx 0) to entities (idx 1..69)
        entity_attn = jnp.mean(last_attn[..., :, 0, 1:], axis=-2)  # (*B, 69)
        entity_attn = jnp.where(entity_mask, entity_attn, jnp.float32(0.0))
        top4_w, top4_idx = jax.lax.top_k(entity_attn, k=4)
        top4_mask_ok = jnp.take_along_axis(entity_mask, top4_idx, axis=-1)
        top4_valid = top4_mask_ok & (top4_w > 1e-6)
        top4_entity_ids = jnp.where(
            top4_valid, top4_idx.astype(jnp.uint8), jnp.uint8(KXR_ATTN_NONE_ID)
        )
        top4_attention_weights = jnp.where(
            top4_valid, top4_w.astype(jnp.float32), jnp.float32(0.0)
        )

        self_ctx = self.self_readout_ln(query[..., 0, :] + self_tok[..., 0, :])
        return self_ctx, top4_entity_ids, top4_attention_weights

    def _step_gru_and_heads(
        self,
        self_ctx: jnp.ndarray,
        carry: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> tuple[PolicyLogits, jnp.ndarray]:
        clean_carry = jnp.where(
            reset_mask[..., None],
            jnp.zeros_like(carry, dtype=jnp.float32),
            carry.astype(jnp.float32),
        )
        new_carry, gru_out = self.actor_gru(clean_carry, self_ctx)

        # Factorized Policy Heads (strictly FP32)
        policy_h = nn.silu(self.policy_trunk(gru_out))
        logits = PolicyLogits(
            move=self.head_move(policy_h),
            aim=self.head_aim(policy_h),
            verb=self.head_verb(policy_h),
            range_tier=self.head_range_tier(policy_h),
        )
        return logits, new_carry.astype(jnp.float32)

    def __call__(
        self,
        obs: ActorObservation,
        carry: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> ActorOutput:
        """Forward pass for one tick over arbitrary leading batch dimensions (*B,).

        Args:
            obs: ActorObservation whose leaves have leading shape (*B, ...).
            carry: GRU hidden state float32[*B, gru_hidden].
            reset_mask: bool[*B] (True zeroes carry prior to GRU step).
        """
        self_ctx, top4_entity_ids, top4_attention_weights = self._encode(obs)
        logits, new_carry = self._step_gru_and_heads(self_ctx, carry, reset_mask)
        return ActorOutput(
            logits=logits,
            carry=new_carry,
            top4_entity_ids=top4_entity_ids,
            top4_attention_weights=top4_attention_weights,
        )

    def forward_sequence(
        self,
        obs_seq: ActorObservation,
        init_carry: jnp.ndarray,
        reset_mask_seq: jnp.ndarray,
    ) -> ActorOutput:
        """Encode full (T, *B) sequence in one batched pass, then scan only the GRU + heads."""
        self_ctx_seq, top4_ids_seq, top4_w_seq = self._encode(obs_seq)

        def _scan_step(
            carry: jnp.ndarray,
            xs: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, tuple[PolicyLogits, jnp.ndarray]]:
            emb_t, rst_t = xs
            logits_t, next_carry = self._step_gru_and_heads(emb_t, carry, rst_t)
            return next_carry, (logits_t, next_carry)

        _, (logits_seq, carry_seq) = jax.lax.scan(
            _scan_step,
            init_carry.astype(jnp.float32),
            (self_ctx_seq, reset_mask_seq),
        )
        return ActorOutput(
            logits=logits_seq,
            carry=carry_seq,
            top4_entity_ids=top4_ids_seq,
            top4_attention_weights=top4_w_seq,
        )


class PrivilegedCTDECritic(nn.Module):
    """Separate-encoder unmasked CTDE Critic outputting FP32 per-team values[2]."""

    config: NetworkConfig = NetworkConfig()

    def setup(self) -> None:
        cfg = self.config
        cdtype = _resolve_compute_dtype(cfg.compute_dtype)

        self.type_emb = self.param(
            "critic_type_emb",
            nn.initializers.normal(stddev=0.02),
            (5, cfg.d_model),
            jnp.float32,
        )
        self.critic_global_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="critic_global_enc")
        self.critic_fighter_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="critic_fighter_enc")
        self.critic_proj_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="critic_proj_enc")
        self.critic_zone_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="critic_zone_enc")
        self.critic_pillar_enc = _EntityMLP(cfg.d_model, compute_dtype=cdtype, name="critic_pillar_enc")

        self.attn_layers = [
            _QueryCrossAttentionBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                ffn_mult=cfg.ffn_mult,
                compute_dtype=cdtype,
                name=f"critic_attn_layer_{layer_idx}",
            )
            for layer_idx in range(cfg.num_attn_layers)
        ]
        self.critic_readout_ln = nn.LayerNorm(
            dtype=jnp.float32, param_dtype=jnp.float32, name="critic_readout_ln"
        )
        self.critic_gru = nn.GRUCell(
            features=cfg.gru_hidden,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            name="critic_gru",
        )
        self.value_trunk = nn.Dense(
            cfg.d_model,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(math.sqrt(2.0)),
            name="value_trunk",
        )
        self.value_head = nn.Dense(
            2,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=_ortho(1.0),
            name="value_head",
        )

    def _encode(self, critic_state: CriticState) -> jnp.ndarray:
        batch_shape = critic_state.global_features.shape[:-1]

        global_tok = self.critic_global_enc(critic_state.global_features)[..., None, :] + self.type_emb[0]
        fighter_toks = self.critic_fighter_enc(critic_state.fighter_tokens) + self.type_emb[1]
        proj_toks = self.critic_proj_enc(critic_state.projectile_tokens) + self.type_emb[2]
        zone_toks = self.critic_zone_enc(critic_state.zone_tokens) + self.type_emb[3]
        pillar_toks = self.critic_pillar_enc(critic_state.pillar_tokens) + self.type_emb[4]

        memory = jnp.concatenate(
            [global_tok, fighter_toks, proj_toks, zone_toks, pillar_toks],
            axis=-2,
        )  # (*B, 69, d_model)

        ones = jnp.ones((*batch_shape, 1), dtype=jnp.bool_)
        full_mask = jnp.concatenate(
            [
                ones,
                critic_state.fighter_mask.astype(jnp.bool_),
                critic_state.projectile_mask.astype(jnp.bool_),
                critic_state.zone_mask.astype(jnp.bool_),
                critic_state.pillar_mask.astype(jnp.bool_),
            ],
            axis=-1,
        )  # (*B, 69)

        memory = jnp.where(full_mask[..., None], memory, jnp.float32(0.0))

        query = global_tok  # (*B, 1, d_model)
        for attn_layer in self.attn_layers:
            query, _ = attn_layer(query, memory, full_mask)

        return self.critic_readout_ln(query[..., 0, :] + global_tok[..., 0, :])

    def _step_gru_and_value(
        self,
        global_ctx: jnp.ndarray,
        carry: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        clean_carry = jnp.where(
            reset_mask[..., None],
            jnp.zeros_like(carry, dtype=jnp.float32),
            carry.astype(jnp.float32),
        )
        new_carry, gru_out = self.critic_gru(clean_carry, global_ctx)
        vh = nn.silu(self.value_trunk(gru_out))
        values = self.value_head(vh).astype(jnp.float32)
        return values, new_carry.astype(jnp.float32)

    def __call__(
        self,
        critic_state: CriticState,
        carry: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass for one tick over arbitrary leading batch dimensions (*B,).

        Returns:
            values: float32[*B, 2] (value for Team 0 and Team 1)
            new_carry: float32[*B, gru_hidden]
        """
        global_ctx = self._encode(critic_state)
        return self._step_gru_and_value(global_ctx, carry, reset_mask)

    def forward_sequence(
        self,
        critic_seq: CriticState,
        init_carry: jnp.ndarray,
        reset_mask_seq: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Encode full (T, *B) sequence in one batched pass, then scan only the GRU + value head."""
        global_ctx_seq = self._encode(critic_seq)

        def _scan_step(
            carry: jnp.ndarray,
            xs: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
            emb_t, rst_t = xs
            values_t, next_carry = self._step_gru_and_value(emb_t, carry, rst_t)
            return next_carry, (values_t, next_carry)

        _, (values_seq, carry_seq) = jax.lax.scan(
            _scan_step,
            init_carry.astype(jnp.float32),
            (global_ctx_seq, reset_mask_seq),
        )
        return values_seq, carry_seq


def mask_logits(logits: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Apply strict -1e9 masking to invalid logits in FP32, guarding all-False masks."""
    mask_b = mask.astype(jnp.bool_)
    any_valid = jnp.any(mask_b, axis=-1, keepdims=True)
    fallback = jnp.eye(1, logits.shape[-1], dtype=jnp.bool_)
    safe_mask = jnp.where(any_valid, mask_b, fallback)
    return jnp.where(safe_mask, logits.astype(jnp.float32), jnp.float32(MASK_FILL_VALUE))


def masked_probs(logits: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Compute exact-zero probabilities on invalid actions."""
    mask_b = mask.astype(jnp.bool_)
    ml = mask_logits(logits, mask_b)
    probs = jax.nn.softmax(ml, axis=-1)
    probs = jnp.where(mask_b, probs, jnp.float32(0.0))
    return probs


def _head_log_prob_and_entropy(
    logits: jnp.ndarray,
    mask: jnp.ndarray,
    action: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute masked log-prob and entropy for one head, zeroing degenerate (<=1 valid) heads."""
    mask_b = mask.astype(jnp.bool_)
    valid_count = jnp.sum(mask_b.astype(jnp.int32), axis=-1)
    non_degenerate = valid_count > 1

    ml = mask_logits(logits, mask_b)
    log_probs = jax.nn.log_softmax(ml, axis=-1)
    probs = jnp.where(mask_b, jax.nn.softmax(ml, axis=-1), jnp.float32(0.0))

    safe_act = jnp.clip(action.astype(jnp.int32), 0, logits.shape[-1] - 1)
    raw_lp = jnp.take_along_axis(log_probs, safe_act[..., None], axis=-1)[..., 0]
    raw_ent = -jnp.sum(jnp.where(mask_b, probs * log_probs, jnp.float32(0.0)), axis=-1)

    lp = jnp.where(non_degenerate, raw_lp, jnp.float32(0.0))
    ent = jnp.where(non_degenerate, raw_ent, jnp.float32(0.0))
    return lp.astype(jnp.float32), ent.astype(jnp.float32)


def evaluate_actions(
    logits: PolicyLogits,
    mask: ActionMask,
    action: Action,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate factorized log-prob and entropy with conditional range_tier gating."""
    move_lp, move_ent = _head_log_prob_and_entropy(logits.move, mask.move, action.move)
    aim_lp, aim_ent = _head_log_prob_and_entropy(logits.aim, mask.aim, action.aim)
    verb_lp, verb_ent = _head_log_prob_and_entropy(logits.verb, mask.verb, action.verb)
    rt_lp, rt_ent = _head_log_prob_and_entropy(logits.range_tier, mask.range_tier, action.range_tier)

    # Gate range_tier log-prob & entropy to 0.0 whenever sampled verb is NOT ground-targeted
    safe_verb = jnp.clip(action.verb.astype(jnp.int32), 0, NUM_VERBS - 1)
    is_ground = VERB_IS_GROUND_TARGETED[safe_verb]
    rt_lp = jnp.where(is_ground, rt_lp, jnp.float32(0.0))
    rt_ent = jnp.where(is_ground, rt_ent, jnp.float32(0.0))

    total_lp = (move_lp + aim_lp + verb_lp + rt_lp).astype(jnp.float32)
    total_ent = (move_ent + aim_ent + verb_ent + rt_ent).astype(jnp.float32)
    return total_lp, total_ent


def sample_action(
    rng_key: jnp.ndarray,
    logits: PolicyLogits,
    mask: ActionMask,
) -> tuple[Action, jnp.ndarray, jnp.ndarray]:
    """Sample a factorized action from masked logits and return (action, log_prob, entropy)."""
    k_move, k_aim, k_verb, k_rt = jax.random.split(rng_key, 4)

    move = jax.random.categorical(k_move, mask_logits(logits.move, mask.move), axis=-1).astype(jnp.int32)
    aim = jax.random.categorical(k_aim, mask_logits(logits.aim, mask.aim), axis=-1).astype(jnp.int32)
    verb = jax.random.categorical(k_verb, mask_logits(logits.verb, mask.verb), axis=-1).astype(jnp.int32)
    raw_rt = jax.random.categorical(
        k_rt, mask_logits(logits.range_tier, mask.range_tier), axis=-1
    ).astype(jnp.int32)

    is_ground = VERB_IS_GROUND_TARGETED[jnp.clip(verb, 0, NUM_VERBS - 1)]
    range_tier = jnp.where(is_ground, raw_rt, jnp.int32(0))

    action = Action(move=move, aim=aim, verb=verb, range_tier=range_tier)
    log_prob, entropy = evaluate_actions(logits, mask, action)
    return action, log_prob, entropy


def init_actor_carry(batch_shape: tuple[int, ...], config: NetworkConfig = NetworkConfig()) -> jnp.ndarray:
    """Create zero-initialized Actor GRU carry of shape (*batch_shape, gru_hidden)."""
    return jnp.zeros((*batch_shape, config.gru_hidden), dtype=jnp.float32)


def init_critic_carry(batch_shape: tuple[int, ...], config: NetworkConfig = NetworkConfig()) -> jnp.ndarray:
    """Create zero-initialized Critic GRU carry of shape (*batch_shape, gru_hidden)."""
    return jnp.zeros((*batch_shape, config.gru_hidden), dtype=jnp.float32)


def _dummy_actor_obs() -> ActorObservation:
    return ActorObservation(
        self_features=jnp.zeros((MAX_FIGHTERS, 48), dtype=jnp.float32),
        fighter_tokens=jnp.zeros((MAX_FIGHTERS, MAX_FIGHTERS, 24), dtype=jnp.float32),
        fighter_mask=jnp.ones((MAX_FIGHTERS, MAX_FIGHTERS), dtype=jnp.bool_),
        projectile_tokens=jnp.zeros((MAX_FIGHTERS, MAX_PROJECTILES, 14), dtype=jnp.float32),
        projectile_mask=jnp.zeros((MAX_FIGHTERS, MAX_PROJECTILES), dtype=jnp.bool_),
        zone_tokens=jnp.zeros((MAX_FIGHTERS, MAX_ZONES, 14), dtype=jnp.float32),
        zone_mask=jnp.zeros((MAX_FIGHTERS, MAX_ZONES), dtype=jnp.bool_),
        pillar_tokens=jnp.zeros((MAX_FIGHTERS, MAX_PILLARS, 10), dtype=jnp.float32),
        pillar_mask=jnp.zeros((MAX_FIGHTERS, MAX_PILLARS), dtype=jnp.bool_),
        global_features=jnp.zeros((MAX_FIGHTERS, 12), dtype=jnp.float32),
    )


def _dummy_critic_state() -> CriticState:
    return CriticState(
        fighter_tokens=jnp.zeros((MAX_FIGHTERS, 32), dtype=jnp.float32),
        fighter_mask=jnp.ones((MAX_FIGHTERS,), dtype=jnp.bool_),
        projectile_tokens=jnp.zeros((MAX_PROJECTILES, 14), dtype=jnp.float32),
        projectile_mask=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.bool_),
        zone_tokens=jnp.zeros((MAX_ZONES, 14), dtype=jnp.float32),
        zone_mask=jnp.zeros((MAX_ZONES,), dtype=jnp.bool_),
        pillar_tokens=jnp.zeros((MAX_PILLARS, 10), dtype=jnp.float32),
        pillar_mask=jnp.zeros((MAX_PILLARS,), dtype=jnp.bool_),
        global_features=jnp.zeros((16,), dtype=jnp.float32),
    )


def init_rl_params(rng_key: jnp.ndarray, config: NetworkConfig = NetworkConfig()) -> RLParams:
    """Initialize completely disjoint Actor and Privileged CTDE Critic parameter trees."""
    configure_jax_fp32()
    k_actor, k_critic = jax.random.split(rng_key)
    actor = EntityAttentionActor(config=config)
    critic = PrivilegedCTDECritic(config=config)

    actor_params = actor.init(
        k_actor,
        _dummy_actor_obs(),
        init_actor_carry((MAX_FIGHTERS,), config),
        jnp.zeros((MAX_FIGHTERS,), dtype=jnp.bool_),
    )
    critic_params = critic.init(
        k_critic,
        _dummy_critic_state(),
        init_critic_carry((), config),
        jnp.bool_(False),
    )
    return RLParams(actor=actor_params, critic=critic_params)
