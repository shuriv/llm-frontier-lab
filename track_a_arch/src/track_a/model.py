"""Unified modular JAX Transformer supporting Vanilla, mHC, Engram, Looped, and ECHO-MTP."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .config import ModelConfig
from .engram import compute_ngram_hash_indices, engram_forward, init_engram_params
from .layers import (
    attention_forward,
    init_attention_params,
    init_swiglu_params,
    precompute_rope,
    rms_norm,
    swiglu_forward,
)
from .mhc import init_mhc_params, mhc_apply_sublayer


def _init_block_params(key: jax.Array, cfg: ModelConfig, resid_scale: float) -> dict[str, Any]:
    k_attn, k_mlp, k_mhc1, k_mhc2 = jax.random.split(key, 4)
    block: dict[str, Any] = {
        "attn": init_attention_params(k_attn, cfg, resid_scale=resid_scale),
        "mlp": init_swiglu_params(k_mlp, cfg, resid_scale=resid_scale),
    }
    if cfg.mhc_streams > 1:
        block["mhc_attn"] = init_mhc_params(k_mhc1, cfg.d_model, cfg.mhc_streams)
        block["mhc_mlp"] = init_mhc_params(k_mhc2, cfg.d_model, cfg.mhc_streams)
    return block


def _block_forward(
    block_params: dict[str, Any],
    x_streams: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
) -> jax.Array:
    """Run one Transformer block over x_streams of shape (B, T, S, D)."""
    if cfg.mhc_streams == 1:
        x = x_streams[:, :, 0, :]
        x = x + attention_forward(block_params["attn"], x, cos, sin, cfg)
        x = x + swiglu_forward(block_params["mlp"], x, cfg)
        return x[:, :, None, :]

    x_streams = mhc_apply_sublayer(
        block_params["mhc_attn"],
        x_streams,
        lambda u: attention_forward(block_params["attn"], u, cos, sin, cfg),
        num_streams=cfg.mhc_streams,
        sinkhorn_iters=cfg.mhc_sinkhorn_iters,
    )
    x_streams = mhc_apply_sublayer(
        block_params["mhc_mlp"],
        x_streams,
        lambda u: swiglu_forward(block_params["mlp"], u, cfg),
        num_streams=cfg.mhc_streams,
        sinkhorn_iters=cfg.mhc_sinkhorn_iters,
    )
    return x_streams


def init_model_params(key: jax.Array, cfg: ModelConfig) -> dict[str, Any]:
    """Initialize full model PyTree according to ModelConfig."""
    resid_scale = (2.0 * max(cfg.effective_depth, 1)) ** -0.5

    k_emb, k_pre, k_core, k_coda, k_eng, k_loop, k_head, k_mtp = jax.random.split(key, 8)
    params: dict[str, Any] = {
        "embed": {
            "wte": jax.random.normal(k_emb, (cfg.vocab_size, cfg.d_model), dtype=jnp.float32) * 0.02,
        },
        "prelude": {},
        "core": {},
        "coda": {},
        "final_norm": jnp.ones((cfg.d_model,), dtype=jnp.float32),
    }

    pre_keys = jax.random.split(k_pre, max(cfg.prelude_layers, 1))
    for i in range(cfg.prelude_layers):
        params["prelude"][f"layer_{i}"] = _init_block_params(pre_keys[i], cfg, resid_scale)

    core_keys = jax.random.split(k_core, max(cfg.core_layers, 1))
    for i in range(cfg.core_layers):
        params["core"][f"layer_{i}"] = _init_block_params(core_keys[i], cfg, resid_scale)

    coda_keys = jax.random.split(k_coda, max(cfg.coda_layers, 1))
    for i in range(cfg.coda_layers):
        params["coda"][f"layer_{i}"] = _init_block_params(coda_keys[i], cfg, resid_scale)

    if cfg.use_engram:
        eng_keys = jax.random.split(k_eng, max(len(cfg.engram_layers), 1))
        params["engram"] = {}
        for idx, layer_id in enumerate(cfg.engram_layers):
            params["engram"][f"layer_{layer_id}"] = init_engram_params(eng_keys[idx], cfg)

    if cfg.num_loops > 1:
        # Per-loop step embedding + prelude anchor injection gate (prevents drift across loops)
        params["loop"] = {
            "step_emb": jax.random.normal(k_loop, (cfg.num_loops, cfg.d_model), dtype=jnp.float32) * 0.02,
            "anchor_gate": jnp.full((cfg.num_loops,), -2.0, dtype=jnp.float32),  # sigmoid(-2) ~ 0.12
        }

    if not cfg.tie_embeddings:
        params["lm_head"] = jax.random.normal(
            k_head, (cfg.d_model, cfg.vocab_size), dtype=jnp.float32
        ) * (cfg.d_model ** -0.5)

    if cfg.mtp_steps > 0:
        # ECHO-style lightweight MTP projection reusing the last coda block (or last core block)
        params["mtp"] = {
            "norm_h": jnp.ones((cfg.d_model,), dtype=jnp.float32),
            "norm_e": jnp.ones((cfg.d_model,), dtype=jnp.float32),
            "proj": jax.random.normal(k_mtp, (2 * cfg.d_model, cfg.d_model), dtype=jnp.float32)
            * ((2 * cfg.d_model) ** -0.5),
        }

    return params


def _lm_head_logits(params: dict[str, Any], h: jax.Array, cfg: ModelConfig) -> jax.Array:
    h_norm = rms_norm(h, params["final_norm"]).astype(cfg.compute_dtype)
    if cfg.tie_embeddings:
        w = params["embed"]["wte"].astype(cfg.compute_dtype)
        return jnp.matmul(h_norm, w.T).astype(jnp.float32)
    return jnp.matmul(h_norm, params["lm_head"].astype(cfg.compute_dtype)).astype(jnp.float32)


def forward_model(
    params: dict[str, Any],
    token_ids: jax.Array,
    cfg: ModelConfig,
    return_hidden: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Forward pass returning next-token logits (B, T, V) in float32."""
    b, t = token_ids.shape
    dtype = cfg.compute_dtype
    cos, sin = precompute_rope(t, cfg.head_dim, theta=cfg.rope_theta)

    # Token embedding -> expand into S streams: (B, T, S, D)
    emb = params["embed"]["wte"].astype(dtype)[token_ids]
    x_streams = jnp.broadcast_to(emb[:, :, None, :], (b, t, cfg.mhc_streams, cfg.d_model))

    hash_indices = None
    if cfg.use_engram:
        hash_indices = compute_ngram_hash_indices(
            token_ids,
            ngram_orders=cfg.engram_ngram_orders,
            num_heads=cfg.engram_num_heads,
            table_size=cfg.engram_table_size,
        )

    block_fn = jax.checkpoint(_block_forward, static_argnums=(4,)) if cfg.remat else _block_forward

    # 1. Prelude layers (with optional Engram memory injection at specified early layers)
    for i in range(cfg.prelude_layers):
        x_streams = block_fn(params["prelude"][f"layer_{i}"], x_streams, cos, sin, cfg)
        if cfg.use_engram and i in cfg.engram_layers:
            x_streams = engram_forward(params["engram"][f"layer_{i}"], x_streams, hash_indices, cfg)

    # 2. Core layers (repeated num_loops times for Looped Transformer)
    prelude_anchor = x_streams
    for loop_idx in range(cfg.num_loops):
        if cfg.num_loops > 1:
            step_vec = params["loop"]["step_emb"][loop_idx].astype(dtype)[None, None, None, :]
            if loop_idx > 0:
                g = jax.nn.sigmoid(params["loop"]["anchor_gate"][loop_idx]).astype(dtype)
                x_streams = (1.0 - g) * x_streams + g * prelude_anchor + step_vec
            else:
                x_streams = x_streams + step_vec
        for i in range(cfg.core_layers):
            x_streams = block_fn(params["core"][f"layer_{i}"], x_streams, cos, sin, cfg)

    # 3. Coda layers
    for i in range(cfg.coda_layers):
        x_streams = block_fn(params["coda"][f"layer_{i}"], x_streams, cos, sin, cfg)

    # Collapse streams to (B, T, D)
    h_final = jnp.mean(x_streams, axis=2)
    logits = _lm_head_logits(params, h_final, cfg)
    if return_hidden:
        return logits, h_final
    return logits


def compute_loss_and_metrics(
    params: dict[str, Any],
    input_ids: jax.Array,
    target_ids: jax.Array,
    cfg: ModelConfig,
    bytes_per_token: float = 4.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute next-token cross-entropy loss (+ optional ECHO/MTP auxiliary loss) and BPB."""
    logits, h_final = forward_model(params, input_ids, cfg, return_hidden=True)

    # Standard next-token loss (computed in float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, target_ids[..., None], axis=-1)[..., 0]
    ntp_loss = jnp.mean(nll)
    total_loss = ntp_loss

    metrics: dict[str, jax.Array] = {
        "loss": ntp_loss,
        "bpb": ntp_loss / (jnp.log(2.0) * bytes_per_token),
    }

    # Optional ECHO-style Multi-Token Prediction (predicts target_ids[:, 1:] from h_final[:, :-1] + embed(target[:, :-1]))
    if cfg.mtp_steps > 0 and input_ids.shape[1] > 1:
        dtype = cfg.compute_dtype
        b, t = input_ids.shape
        h_prev = h_final[:, :-1, :]  # (B, T-1, D)
        next_tok_emb = params["embed"]["wte"].astype(dtype)[target_ids[:, :-1]]  # (B, T-1, D)

        fused = jnp.concatenate(
            [
                rms_norm(h_prev, params["mtp"]["norm_h"]).astype(dtype),
                rms_norm(next_tok_emb, params["mtp"]["norm_e"]).astype(dtype),
            ],
            axis=-1,
        )
        mtp_h = jnp.matmul(fused, params["mtp"]["proj"].astype(dtype))  # (B, T-1, D)

        # ECHO weight reuse: pass through the last coda (or core) block in single-stream or expanded stream
        cos, sin = precompute_rope(t - 1, cfg.head_dim, theta=cfg.rope_theta)
        reuse_block = (
            params["coda"][f"layer_{cfg.coda_layers - 1}"]
            if cfg.coda_layers > 0
            else params["core"][f"layer_{cfg.core_layers - 1}"]
        )
        mtp_streams = jnp.broadcast_to(mtp_h[:, :, None, :], (b, t - 1, cfg.mhc_streams, cfg.d_model))
        mtp_streams = _block_forward(reuse_block, mtp_streams, cos, sin, cfg)
        mtp_out = jnp.mean(mtp_streams, axis=2)

        mtp_logits = _lm_head_logits(params, mtp_out, cfg)
        mtp_log_probs = jax.nn.log_softmax(mtp_logits, axis=-1)
        mtp_targets = target_ids[:, 1:]
        mtp_nll = -jnp.take_along_axis(mtp_log_probs, mtp_targets[..., None], axis=-1)[..., 0]
        mtp_loss = jnp.mean(mtp_nll)

        total_loss = ntp_loss + cfg.mtp_loss_weight * mtp_loss
        metrics["mtp_loss"] = mtp_loss
        metrics["total_loss"] = total_loss
    else:
        metrics["total_loss"] = total_loss

    return total_loss, metrics
