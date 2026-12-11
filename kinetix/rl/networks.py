"""Entity-Attention + GRU Actor and Separate-Encoder Privileged CTDE Critic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from kinetix.rl.checkpoint import configure_jax_fp32
from kinetix.sim.abilities import VERB_IS_AIMED, VERB_IS_GROUND_TARGETED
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
    d_ent: int = 48
    d_kv: int = 64
    num_heads: int = 4
    num_attn_layers: int = 2
    gru_hidden: int = 192
    ffn_mult: int = 2
    critic_d_model: int = 64
    critic_d_ent: int = 32
    critic_d_kv: int = 64
    critic_num_heads: int = 4
    critic_num_attn_layers: int = 1
    critic_gru_hidden: int = 128
    critic_ffn_mult: int = 2
    compute_dtype: str = "float32"


class RLParams(NamedTuple):
    """Disjoint parameter PyTrees for Actor and Privileged CTDE Critic."""

    actor: Any
    critic: Any


class PolicyLogits(NamedTuple):
    """Unmasked policy head logits, with aim conditioned on the selected verb."""

    move: jnp.ndarray  # float32[..., 9]
    aim: jnp.ndarray  # float32[..., 33]
    verb: jnp.ndarray  # float32[..., 16]
    range_tier: jnp.ndarray  # float32[..., 4]


class ActorOutput(NamedTuple):
    """Outputs of EntityAttentionActor including zero-cost KXR1 attention telemetry."""

    logits: PolicyLogits
    policy_h: jnp.ndarray
    carry: jnp.ndarray  # float32[..., gru_hidden]
    top4_entity_ids: jnp.ndarray  # uint8[..., 4]
    top4_attention_weights: jnp.ndarray  # float32[..., 4]


def _ortho(scale: float) -> nn.initializers.Initializer:
    return nn.initializers.orthogonal(scale=scale)


class _Linear(nn.Module):
    """Linear layer with FP32 parameters and FP32-accumulating mixed-precision dot_general."""

    features: int
    compute_dtype: str = "float32"
    use_bias: bool = True
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_normal()

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        dot_dtype = _resolve_compute_dtype(self.compute_dtype)
        in_features = x.shape[-1]
        kernel = self.param("kernel", self.kernel_init, (in_features, self.features), jnp.float32)
        x_in = x.astype(dot_dtype)
        k_in = kernel.astype(dot_dtype)
        # Operand cast + FP32 preferred_element_type lowers natively on both CUDA T4 (FP16) and TPU v5e (BF16).
        y = jax.lax.dot_general(
            x_in,
            k_in,
            (((x_in.ndim - 1,), (0,)), ((), ())),
            precision=jax.lax.Precision.DEFAULT if dot_dtype != jnp.float32 else None,
            preferred_element_type=jnp.float32,
        )
        if self.use_bias:
            bias = self.param("bias", nn.initializers.zeros_init(), (self.features,), jnp.float32)
            y = y + bias
        return y.astype(jnp.float32)


class _EntityKVEncoder(nn.Module):
    """Nonlinear bottleneck projecting entity features directly to shared (K, V) without LayerNorm."""

    d_ent: int
    d_kv: int
    compute_dtype: str = "float32"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = _Linear(
            self.d_ent,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(math.sqrt(2.0)),
            name="ent_in",
        )(x)
        h = nn.silu(h)
        return _Linear(
            2 * self.d_kv,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(1.0),
            name="ent_kv",
        )(h)


class _QueryEncoder(nn.Module):
    """Two-layer encoder for the single anchor query token (self or global)."""

    d_model: int
    compute_dtype: str = "float32"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = _Linear(
            self.d_model,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(math.sqrt(2.0)),
            name="q_in",
        )(x)
        h = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="q_ln1")(h)
        h = nn.silu(h)
        h = _Linear(
            self.d_model,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(1.0),
            name="q_out",
        )(h)
        return nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="q_ln2")(h)


class _QueryCrossAttentionBlock(nn.Module):
    """Pre-LN Query Cross-Attention block over pre-projected shared (K, V) with -1e9 masking."""

    d_model: int
    d_kv: int
    num_heads: int
    ffn_mult: int = 2
    compute_dtype: str = "float32"

    @nn.compact
    def __call__(
        self,
        query: jnp.ndarray,
        k: jnp.ndarray,
        v: jnp.ndarray,
        memory_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply masked cross-attention from query to shared (K, V) and FFN on query only.

        Args:
            query: float32[..., 1, d_model]
            k: float32[..., num_heads, L, kv_head_dim]
            v: float32[..., num_heads, L, kv_head_dim]
            memory_mask: bool[..., L] (index 0 is always valid anchor)
        Returns:
            updated_query: float32[..., 1, d_model]
            attn_weights: float32[..., num_heads, 1, L]
        """
        assert self.d_kv % self.num_heads == 0, "d_kv must be divisible by num_heads"
        kv_head_dim = self.d_kv // self.num_heads

        q_in = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="query_ln")(query)
        q = _Linear(
            self.d_kv,
            use_bias=False,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(1.0),
            name="q_proj",
        )(q_in)

        batch_shape = query.shape[:-2]
        mem_len = k.shape[-2]
        q = jnp.swapaxes(q.reshape(*batch_shape, 1, self.num_heads, kv_head_dim), -3, -2)

        # Attention dot-product, scaling, -1e9 masking, and softmax strictly in FP32
        scale = jnp.float32(1.0 / math.sqrt(float(kv_head_dim)))
        scores = jnp.einsum("...hqd,...hkd->...hqk", q, k.astype(jnp.float32)) * scale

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

        attn_out = jnp.einsum("...hqk,...hkd->...hqd", attn_weights, v.astype(jnp.float32))
        attn_out = jnp.swapaxes(attn_out, -3, -2).reshape(*batch_shape, 1, self.d_kv)
        attn_out = _Linear(
            self.d_model,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(1.0),
            name="out_proj",
        )(attn_out)

        x = query.astype(jnp.float32) + attn_out
        ff_in = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="ffn_ln")(x)
        ff = _Linear(
            self.d_model * self.ffn_mult,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(math.sqrt(2.0)),
            name="ffn_in",
        )(ff_in)
        ff = nn.silu(ff)
        ff = _Linear(
            self.d_model,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(1.0),
            name="ffn_out",
        )(ff)
        return (x + ff).astype(jnp.float32), attn_weights.astype(jnp.float32)


class _FusedGRU(nn.Module):
    """Fused GRU supporting hoisted input projection and single-GEMM recurrent step."""

    hidden_size: int
    compute_dtype: str = "float32"

    def setup(self) -> None:
        self.wi = _Linear(
            3 * self.hidden_size,
            compute_dtype=self.compute_dtype,
            kernel_init=nn.initializers.lecun_normal(),
            name="wi",
        )
        self.wh = _Linear(
            3 * self.hidden_size,
            compute_dtype=self.compute_dtype,
            kernel_init=_ortho(1.0),
            name="wh",
        )

    def project_input(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.wi(x).astype(jnp.float32)

    def step_preprojected(
        self,
        carry: jnp.ndarray,
        gi: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        clean_h = jnp.where(
            reset_mask[..., None],
            jnp.zeros_like(carry, dtype=jnp.float32),
            carry.astype(jnp.float32),
        )
        gh = self.wh(clean_h).astype(jnp.float32)
        i_r, i_z, i_n = jnp.split(gi.astype(jnp.float32), 3, axis=-1)
        h_r, h_z, h_n = jnp.split(gh, 3, axis=-1)
        r = jax.nn.sigmoid(i_r + h_r)
        z = jax.nn.sigmoid(i_z + h_z)
        n = jnp.tanh(i_n + r * h_n)
        return ((1.0 - z) * n + z * clean_h).astype(jnp.float32)

    def __call__(
        self,
        carry: jnp.ndarray,
        x: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        gi = self.project_input(x)
        return self.step_preprojected(carry, gi, reset_mask)


def _split_shared_kv(
    kv: jnp.ndarray,
    batch_shape: tuple[int, ...],
    mem_len: int,
    num_heads: int,
    d_kv: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Split (*B, L, 2 * d_kv) into K and V of shape (*B, num_heads, L, kv_head_dim)."""
    kv_head_dim = d_kv // num_heads
    k_raw, v_raw = jnp.split(kv, 2, axis=-1)
    k = jnp.swapaxes(k_raw.reshape(*batch_shape, mem_len, num_heads, kv_head_dim), -3, -2)
    v = jnp.swapaxes(v_raw.reshape(*batch_shape, mem_len, num_heads, kv_head_dim), -3, -2)
    return k.astype(jnp.float32), v.astype(jnp.float32)


class EntityAttentionActor(nn.Module):
    """Egocentric Entity-Attention + GRU Actor with factorized heads and KXR1 telemetry."""

    config: NetworkConfig = NetworkConfig()

    def setup(self) -> None:
        cfg = self.config
        _resolve_compute_dtype(cfg.compute_dtype)
        cdtype = cfg.compute_dtype

        self.type_kv_bias = self.param(
            "entity_type_kv_bias",
            nn.initializers.normal(stddev=0.02),
            (6, 2 * cfg.d_kv),
            jnp.float32,
        )
        self.self_query_enc = _QueryEncoder(cfg.d_model, compute_dtype=cdtype, name="self_query_enc")
        self.self_kv_enc = _EntityKVEncoder(cfg.d_ent, cfg.d_kv, compute_dtype=cdtype, name="self_kv_enc")
        self.fighter_enc = _EntityKVEncoder(cfg.d_ent, cfg.d_kv, compute_dtype=cdtype, name="fighter_enc")
        self.proj_enc = _EntityKVEncoder(cfg.d_ent, cfg.d_kv, compute_dtype=cdtype, name="proj_enc")
        self.zone_enc = _EntityKVEncoder(cfg.d_ent, cfg.d_kv, compute_dtype=cdtype, name="zone_enc")
        self.pillar_enc = _EntityKVEncoder(cfg.d_ent, cfg.d_kv, compute_dtype=cdtype, name="pillar_enc")
        self.global_enc = _EntityKVEncoder(cfg.d_ent, cfg.d_kv, compute_dtype=cdtype, name="global_enc")

        self.attn_layers = [
            _QueryCrossAttentionBlock(
                d_model=cfg.d_model,
                d_kv=cfg.d_kv,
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
        self.actor_gru = _FusedGRU(
            hidden_size=cfg.gru_hidden,
            compute_dtype=cdtype,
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
        self.verb_embed = nn.Embed(NUM_VERBS, 16, dtype=jnp.float32, param_dtype=jnp.float32)
        self.aim_mlp = nn.Dense(cfg.d_model // 2, dtype=jnp.float32, param_dtype=jnp.float32)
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
            bias_init=lambda k, s, d: jnp.zeros(s, dtype=d).at[0].set(1.5),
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
        cfg = self.config
        batch_shape = obs.self_features.shape[:-1]

        self_tok = self.self_query_enc(obs.self_features)[..., None, :]
        self_kv = self.self_kv_enc(obs.self_features)[..., None, :] + self.type_kv_bias[0]
        fighter_kv = self.fighter_enc(obs.fighter_tokens) + self.type_kv_bias[1]
        proj_kv = self.proj_enc(obs.projectile_tokens) + self.type_kv_bias[2]
        zone_kv = self.zone_enc(obs.zone_tokens) + self.type_kv_bias[3]
        pillar_kv = self.pillar_enc(obs.pillar_tokens) + self.type_kv_bias[4]
        global_kv = self.global_enc(obs.global_features)[..., None, :] + self.type_kv_bias[5]

        # Entity token order matches KXR1 telemetry IDs:
        #   0..3 fighters, 4..35 projectiles, 36..51 zones, 52..67 pillars, 68 shrine/global
        kv_memory = jnp.concatenate(
            [self_kv, fighter_kv, proj_kv, zone_kv, pillar_kv, global_kv],
            axis=-2,
        )  # (*B, 70, 2 * d_kv)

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

        kv_memory = jnp.where(full_mask[..., None], kv_memory, jnp.float32(0.0))
        shared_k, shared_v = _split_shared_kv(
            kv_memory, batch_shape, kv_memory.shape[-2], cfg.num_heads, cfg.d_kv
        )

        query = self_tok  # (*B, 1, d_model)
        last_attn = None
        for attn_layer in self.attn_layers:
            query, last_attn = attn_layer(query, shared_k, shared_v, full_mask)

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

    def aim_for_verb(self, policy_h: jnp.ndarray, verb: jnp.ndarray) -> jnp.ndarray:
        aim_h = nn.silu(self.aim_mlp(jnp.concatenate([policy_h, self.verb_embed(verb)], axis=-1)))
        return self.head_aim(aim_h)

    def _policy_heads(self, policy_h: jnp.ndarray, action_verb: jnp.ndarray | None) -> PolicyLogits:
        if action_verb is None:
            action_verb = jnp.zeros(policy_h.shape[:-1], dtype=jnp.int32)
        return PolicyLogits(
            move=self.head_move(policy_h),
            aim=self.aim_for_verb(policy_h, action_verb),
            verb=self.head_verb(policy_h),
            range_tier=self.head_range_tier(policy_h),
        )

    def __call__(
        self,
        obs: ActorObservation,
        carry: jnp.ndarray,
        reset_mask: jnp.ndarray,
        action_verb: jnp.ndarray | None = None,
    ) -> ActorOutput:
        """Forward pass for one tick over arbitrary leading batch dimensions (*B,).

        Args:
            obs: ActorObservation whose leaves have leading shape (*B, ...).
            carry: GRU hidden state float32[*B, gru_hidden].
            reset_mask: bool[*B] (True zeroes carry prior to GRU step).
        """
        self_ctx, top4_entity_ids, top4_attention_weights = self._encode(obs)
        new_carry = self.actor_gru(carry, self_ctx, reset_mask)
        policy_h = nn.silu(self.policy_trunk(new_carry))
        logits = self._policy_heads(policy_h, action_verb)
        return ActorOutput(
            logits=logits,
            policy_h=policy_h,
            carry=new_carry,
            top4_entity_ids=top4_entity_ids,
            top4_attention_weights=top4_attention_weights,
        )

    def forward_sequence(
        self,
        obs_seq: ActorObservation,
        init_carry: jnp.ndarray,
        reset_mask_seq: jnp.ndarray,
        action_verb: jnp.ndarray | None = None,
    ) -> ActorOutput:
        """Encode full (T, *B) sequence, hoist GRU input proj + heads, and scan only recurrent GEMM."""
        self_ctx_seq, top4_ids_seq, top4_w_seq = self._encode(obs_seq)
        gi_seq = self.actor_gru.project_input(self_ctx_seq)

        def _scan_step(
            carry: jnp.ndarray,
            xs: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            gi_t, rst_t = xs
            next_carry = self.actor_gru.step_preprojected(carry, gi_t, rst_t)
            return next_carry, next_carry

        _, carry_seq = jax.lax.scan(
            _scan_step,
            init_carry.astype(jnp.float32),
            (gi_seq, reset_mask_seq),
        )
        policy_h = nn.silu(self.policy_trunk(carry_seq))
        logits_seq = self._policy_heads(policy_h, action_verb)
        return ActorOutput(
            logits=logits_seq,
            policy_h=policy_h,
            carry=carry_seq,
            top4_entity_ids=top4_ids_seq,
            top4_attention_weights=top4_w_seq,
        )


class PrivilegedCTDECritic(nn.Module):
    """Lightweight asymmetric separate-encoder CTDE Critic outputting FP32 per-team values[2]."""

    config: NetworkConfig = NetworkConfig()

    def setup(self) -> None:
        cfg = self.config
        _resolve_compute_dtype(cfg.compute_dtype)
        cdtype = cfg.compute_dtype

        self.type_kv_bias = self.param(
            "critic_type_kv_bias",
            nn.initializers.normal(stddev=0.02),
            (5, 2 * cfg.critic_d_kv),
            jnp.float32,
        )
        self.critic_global_query_enc = _QueryEncoder(
            cfg.critic_d_model, compute_dtype=cdtype, name="critic_global_query_enc"
        )
        self.critic_global_kv_enc = _EntityKVEncoder(
            cfg.critic_d_ent, cfg.critic_d_kv, compute_dtype=cdtype, name="critic_global_kv_enc"
        )
        self.critic_fighter_enc = _EntityKVEncoder(
            cfg.critic_d_ent, cfg.critic_d_kv, compute_dtype=cdtype, name="critic_fighter_enc"
        )
        self.critic_proj_enc = _EntityKVEncoder(
            cfg.critic_d_ent, cfg.critic_d_kv, compute_dtype=cdtype, name="critic_proj_enc"
        )
        self.critic_zone_enc = _EntityKVEncoder(
            cfg.critic_d_ent, cfg.critic_d_kv, compute_dtype=cdtype, name="critic_zone_enc"
        )
        self.critic_pillar_enc = _EntityKVEncoder(
            cfg.critic_d_ent, cfg.critic_d_kv, compute_dtype=cdtype, name="critic_pillar_enc"
        )

        self.attn_layers = [
            _QueryCrossAttentionBlock(
                d_model=cfg.critic_d_model,
                d_kv=cfg.critic_d_kv,
                num_heads=cfg.critic_num_heads,
                ffn_mult=cfg.critic_ffn_mult,
                compute_dtype=cdtype,
                name=f"critic_attn_layer_{layer_idx}",
            )
            for layer_idx in range(cfg.critic_num_attn_layers)
        ]
        self.critic_readout_ln = nn.LayerNorm(
            dtype=jnp.float32, param_dtype=jnp.float32, name="critic_readout_ln"
        )
        self.critic_gru = _FusedGRU(
            hidden_size=cfg.critic_gru_hidden,
            compute_dtype=cdtype,
            name="critic_gru",
        )
        self.value_trunk = nn.Dense(
            cfg.critic_d_model,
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
        cfg = self.config
        batch_shape = critic_state.global_features.shape[:-1]

        global_tok = self.critic_global_query_enc(critic_state.global_features)[..., None, :]
        global_kv = (
            self.critic_global_kv_enc(critic_state.global_features)[..., None, :]
            + self.type_kv_bias[0]
        )
        fighter_kv = self.critic_fighter_enc(critic_state.fighter_tokens) + self.type_kv_bias[1]
        proj_kv = self.critic_proj_enc(critic_state.projectile_tokens) + self.type_kv_bias[2]
        zone_kv = self.critic_zone_enc(critic_state.zone_tokens) + self.type_kv_bias[3]
        pillar_kv = self.critic_pillar_enc(critic_state.pillar_tokens) + self.type_kv_bias[4]

        kv_memory = jnp.concatenate(
            [global_kv, fighter_kv, proj_kv, zone_kv, pillar_kv],
            axis=-2,
        )  # (*B, 69, 2 * critic_d_kv)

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

        kv_memory = jnp.where(full_mask[..., None], kv_memory, jnp.float32(0.0))
        shared_k, shared_v = _split_shared_kv(
            kv_memory, batch_shape, kv_memory.shape[-2], cfg.critic_num_heads, cfg.critic_d_kv
        )

        query = global_tok  # (*B, 1, critic_d_model)
        for attn_layer in self.attn_layers:
            query, _ = attn_layer(query, shared_k, shared_v, full_mask)

        return self.critic_readout_ln(query[..., 0, :] + global_tok[..., 0, :])

    def _value_heads(self, gru_out: jnp.ndarray) -> jnp.ndarray:
        vh = nn.silu(self.value_trunk(gru_out))
        return self.value_head(vh).astype(jnp.float32)

    def __call__(
        self,
        critic_state: CriticState,
        carry: jnp.ndarray,
        reset_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass for one tick over arbitrary leading batch dimensions (*B,).

        Returns:
            values: float32[*B, 2] (value for Team 0 and Team 1)
            new_carry: float32[*B, critic_gru_hidden]
        """
        global_ctx = self._encode(critic_state)
        new_carry = self.critic_gru(carry, global_ctx, reset_mask)
        values = self._value_heads(new_carry)
        return values, new_carry

    def forward_sequence(
        self,
        critic_seq: CriticState,
        init_carry: jnp.ndarray,
        reset_mask_seq: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Encode full (T, *B) sequence, hoist GRU input proj + heads, and scan only recurrent GEMM."""
        global_ctx_seq = self._encode(critic_seq)
        gi_seq = self.critic_gru.project_input(global_ctx_seq)

        def _scan_step(
            carry: jnp.ndarray,
            xs: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            gi_t, rst_t = xs
            next_carry = self.critic_gru.step_preprojected(carry, gi_t, rst_t)
            return next_carry, next_carry

        _, carry_seq = jax.lax.scan(
            _scan_step,
            init_carry.astype(jnp.float32),
            (gi_seq, reset_mask_seq),
        )
        values_seq = self._value_heads(carry_seq)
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
    *,
    move_entropy_weight: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate joint log-prob and gated entropy, optionally weighting move entropy only."""
    move_lp, move_ent = _head_log_prob_and_entropy(logits.move, mask.move, action.move)
    aim_lp, aim_ent = _head_log_prob_and_entropy(logits.aim, mask.aim, action.aim)
    verb_lp, verb_ent = _head_log_prob_and_entropy(logits.verb, mask.verb, action.verb)
    rt_lp, rt_ent = _head_log_prob_and_entropy(logits.range_tier, mask.range_tier, action.range_tier)

    # Gate range_tier log-prob to 0.0 whenever sampled verb is NOT ground-targeted
    safe_verb = jnp.clip(action.verb.astype(jnp.int32), 0, NUM_VERBS - 1)
    is_ground = VERB_IS_GROUND_TARGETED[safe_verb]
    is_aimed = VERB_IS_AIMED[safe_verb] & ~(is_ground & (action.range_tier == 0))
    aim_lp = jnp.where(is_aimed, aim_lp, jnp.float32(0.0))
    aim_ent = jnp.where(is_aimed, aim_ent, jnp.float32(0.0))
    rt_lp = jnp.where(is_ground, rt_lp, jnp.float32(0.0))

    # Weight range_tier entropy by analytical probability of selecting a ground-targeted verb
    masked_probs_verb = masked_probs(logits.verb, mask.verb)
    p_ground = jnp.sum(masked_probs_verb * VERB_IS_GROUND_TARGETED.astype(jnp.float32), axis=-1)

    total_lp = (move_lp + aim_lp + verb_lp + rt_lp).astype(jnp.float32)
    total_ent = (
        jnp.float32(move_entropy_weight) * move_ent + aim_ent + verb_ent + p_ground * rt_ent
    ).astype(jnp.float32)
    return total_lp, total_ent


def sample_action(
    rng_key: jnp.ndarray,
    logits: PolicyLogits,
    mask: ActionMask,
    *,
    actor: EntityAttentionActor | None = None,
    params: Any = None,
    policy_h: jnp.ndarray | None = None,
    temperature: float = 1.0,
) -> tuple[Action, jnp.ndarray, jnp.ndarray]:
    """Sample masked heads, optionally conditioning aim on the sampled verb."""
    k_move, k_aim, k_verb, k_rt = jax.random.split(rng_key, 4)
    temperature_scale = jnp.where(jnp.asarray(temperature) > 0.0, temperature, 1.0)

    def select(key, values, allowed):
        scaled = values / temperature_scale
        masked = mask_logits(scaled, allowed)
        return jnp.where(
            jnp.asarray(temperature) <= 0.0,
            jnp.argmax(mask_logits(values, allowed), axis=-1),
            jax.random.categorical(key, masked, axis=-1),
        ).astype(jnp.int32)

    move = select(k_move, logits.move, mask.move)
    verb = select(k_verb, logits.verb, mask.verb)
    raw_rt = select(k_rt, logits.range_tier, mask.range_tier)

    is_ground = VERB_IS_GROUND_TARGETED[jnp.clip(verb, 0, NUM_VERBS - 1)]
    range_tier = jnp.where(is_ground, raw_rt, jnp.int32(0))

    if actor is not None:
        logits = logits._replace(aim=actor.apply(params, policy_h, verb, method=EntityAttentionActor.aim_for_verb))
    aim = select(k_aim, logits.aim, mask.aim)
    action = Action(move=move, aim=aim, verb=verb, range_tier=range_tier)
    scoring_logits = jax.tree.map(lambda x: x / temperature_scale, logits)
    log_prob, entropy = evaluate_actions(scoring_logits, mask, action)
    return action, log_prob, entropy


def init_actor_carry(batch_shape: tuple[int, ...], config: NetworkConfig = NetworkConfig()) -> jnp.ndarray:
    """Create zero-initialized Actor GRU carry of shape (*batch_shape, gru_hidden)."""
    return jnp.zeros((*batch_shape, config.gru_hidden), dtype=jnp.float32)


def init_critic_carry(batch_shape: tuple[int, ...], config: NetworkConfig = NetworkConfig()) -> jnp.ndarray:
    """Create zero-initialized Critic GRU carry of shape (*batch_shape, critic_gru_hidden)."""
    return jnp.zeros((*batch_shape, config.critic_gru_hidden), dtype=jnp.float32)


def _dummy_actor_obs() -> ActorObservation:
    return ActorObservation(
        self_features=jnp.zeros((MAX_FIGHTERS, 63), dtype=jnp.float32),
        fighter_tokens=jnp.zeros((MAX_FIGHTERS, MAX_FIGHTERS, 30), dtype=jnp.float32),
        fighter_mask=jnp.ones((MAX_FIGHTERS, MAX_FIGHTERS), dtype=jnp.bool_),
        projectile_tokens=jnp.zeros((MAX_FIGHTERS, MAX_PROJECTILES, 19), dtype=jnp.float32),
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
        projectile_tokens=jnp.zeros((MAX_PROJECTILES, 19), dtype=jnp.float32),
        projectile_mask=jnp.zeros((MAX_PROJECTILES,), dtype=jnp.bool_),
        zone_tokens=jnp.zeros((MAX_ZONES, 14), dtype=jnp.float32),
        zone_mask=jnp.zeros((MAX_ZONES,), dtype=jnp.bool_),
        pillar_tokens=jnp.zeros((MAX_PILLARS, 10), dtype=jnp.float32),
        pillar_mask=jnp.zeros((MAX_PILLARS,), dtype=jnp.bool_),
        global_features=jnp.zeros((17,), dtype=jnp.float32),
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
