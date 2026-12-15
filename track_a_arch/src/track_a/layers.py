"""Core Transformer building blocks: RMSNorm, RoPE, GQA Self-Attention, SwiGLU MLP."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .config import ModelConfig


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """RMSNorm computed in float32 for numerical stability under bfloat16."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    out = x_f32 * inv_rms
    return (out * weight.astype(jnp.float32)).astype(x.dtype)


def precompute_rope(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
    """Precompute cosine and sine tables of shape (seq_len, head_dim // 2) in float32."""
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) * 2.0 / head_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = jnp.outer(positions, inv_freq)  # (T, head_dim // 2)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    """Apply NeoX-style rotary embeddings to x of shape (B, T, H, D_h)."""
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    half = x_f32.shape[-1] // 2
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]
    # cos, sin: (T, half) -> (1, T, 1, half)
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return jnp.concatenate([out1, out2], axis=-1).astype(orig_dtype)


def _linear_init(key: jax.Array, in_dim: int, out_dim: int, std: float | None = None) -> jax.Array:
    scale = (in_dim ** -0.5) if std is None else std
    return jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * scale


def init_attention_params(key: jax.Array, cfg: ModelConfig, resid_scale: float = 1.0) -> dict[str, jax.Array]:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    d = cfg.d_model
    hd = cfg.head_dim
    q_dim = cfg.n_heads * hd
    kv_dim = cfg.n_kv_heads * hd
    base_std = d ** -0.5

    params: dict[str, jax.Array] = {
        "norm_w": jnp.ones((d,), dtype=jnp.float32),
        "wq": _linear_init(k1, d, q_dim, base_std),
        "wk": _linear_init(k2, d, kv_dim, base_std),
        "wv": _linear_init(k3, d, kv_dim, base_std),
        "wo": _linear_init(k4, q_dim, d, base_std * resid_scale),
    }
    if cfg.qk_norm:
        params["q_norm_w"] = jnp.ones((hd,), dtype=jnp.float32)
        params["k_norm_w"] = jnp.ones((hd,), dtype=jnp.float32)
    return params


def attention_forward(
    params: dict[str, jax.Array],
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
) -> jax.Array:
    """Pre-norm causal Grouped-Query Attention (GQA) with optional QK-Norm."""
    b, t, d = x.shape
    hd = cfg.head_dim
    dtype = cfg.compute_dtype

    h = rms_norm(x, params["norm_w"]).astype(dtype)
    q = jnp.matmul(h, params["wq"].astype(dtype)).reshape(b, t, cfg.n_heads, hd)
    k = jnp.matmul(h, params["wk"].astype(dtype)).reshape(b, t, cfg.n_kv_heads, hd)
    v = jnp.matmul(h, params["wv"].astype(dtype)).reshape(b, t, cfg.n_kv_heads, hd)

    if cfg.qk_norm:
        q = rms_norm(q, params["q_norm_w"])
        k = rms_norm(k, params["k_norm_w"])

    q = apply_rope(q, cos[:t], sin[:t]).astype(dtype)
    k = apply_rope(k, cos[:t], sin[:t]).astype(dtype)

    # Expand KV heads for GQA if needed so dot_product_attention works across all JAX backends
    if cfg.n_kv_heads != cfg.n_heads:
        repeat = cfg.n_heads // cfg.n_kv_heads
        k = jnp.repeat(k, repeat, axis=2)
        v = jnp.repeat(v, repeat, axis=2)

    attn_out = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    attn_out = attn_out.reshape(b, t, cfg.n_heads * hd)
    return jnp.matmul(attn_out, params["wo"].astype(dtype))


def init_swiglu_params(key: jax.Array, cfg: ModelConfig, resid_scale: float = 1.0) -> dict[str, jax.Array]:
    k1, k2, k3 = jax.random.split(key, 3)
    d = cfg.d_model
    ff = cfg.d_ff
    base_std = d ** -0.5
    return {
        "norm_w": jnp.ones((d,), dtype=jnp.float32),
        "w_gate": _linear_init(k1, d, ff, base_std),
        "w_up": _linear_init(k2, d, ff, base_std),
        "w_down": _linear_init(k3, ff, d, (ff ** -0.5) * resid_scale),
    }


def swiglu_forward(
    params: dict[str, jax.Array],
    x: jax.Array,
    cfg: ModelConfig,
) -> jax.Array:
    """Pre-norm SwiGLU FFN."""
    dtype = cfg.compute_dtype
    h = rms_norm(x, params["norm_w"]).astype(dtype)
    gate = jax.nn.silu(jnp.matmul(h, params["w_gate"].astype(dtype)))
    up = jnp.matmul(h, params["w_up"].astype(dtype))
    hidden = gate * up
    return jnp.matmul(hidden, params["w_down"].astype(dtype))
