"""DeepSeek Engram Conditional Memory with multi-branch mHC fusion in Pure JAX.

Implements:
1. Causal N-gram extraction (orders 2, 3, ...) with multi-head multiplicative-XOR hashing
   into O(1) lookup embedding tables.
2. Context-aware gating via RMSNorm(h_t) . RMSNorm(k_t) / sqrt(d).
   Under multi-stream mHC (S > 1), each stream has its own key projection W_{K,s}
   so every branch independently gates how much to trust the retrieved static memory.
3. Local causal depthwise Conv1D + RMSNorm + SiLU refinement + residual addition.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .config import ModelConfig
from .layers import rms_norm

# Distinct large odd 32-bit primes for deterministic multiplicative-XOR hashing
_HASH_PRIMES = (
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1597334677,
    2869860233,
    1911520717,
)


def compute_ngram_hash_indices(
    token_ids: jax.Array,
    ngram_orders: tuple[int, ...],
    num_heads: int,
    table_size: int,
) -> jax.Array:
    """Compute strictly causal multi-head N-gram hash indices.

    Args:
        token_ids: int32 array of shape (B, T)
    Returns:
        indices: int32 array of shape (num_tables, B, T) in [0, table_size - 1]
    """
    b, t = token_ids.shape
    tok_u32 = token_ids.astype(jnp.uint32)
    max_order = max(ngram_orders)

    # Precompute causal left-shifted views: shifted[0] = tok_t, shifted[1] = tok_{t-1}, ...
    shifted: list[jax.Array] = [tok_u32]
    for lag in range(1, max_order):
        pad = jnp.zeros((b, lag), dtype=jnp.uint32)
        shifted.append(jnp.concatenate([pad, tok_u32[:, : t - lag]], axis=1))

    all_indices: list[jax.Array] = []
    table_idx = 0
    mod_u32 = jnp.uint32(table_size)

    for order in ngram_orders:
        for head in range(num_heads):
            salt = jnp.uint32(_HASH_PRIMES[(table_idx + 3) % len(_HASH_PRIMES)] ^ (order * 977 + head * 131))
            h = jnp.full((b, t), salt, dtype=jnp.uint32)
            for lag in range(order):
                mult = jnp.uint32(_HASH_PRIMES[(table_idx + lag * 2 + head) % len(_HASH_PRIMES)])
                h = jnp.bitwise_xor(h, shifted[lag] * mult)
            # Final avalanche mix before modulo
            h = jnp.bitwise_xor(h, jnp.right_shift(h, jnp.uint32(16))) * jnp.uint32(2246822519)
            idx = jnp.remainder(h, mod_u32).astype(jnp.int32)
            all_indices.append(idx)
            table_idx += 1

    return jnp.stack(all_indices, axis=0)  # (num_tables, B, T)


def init_engram_params(key: jax.Array, cfg: ModelConfig) -> dict[str, jax.Array]:
    """Initialize one Engram Conditional Memory module."""
    k1, k2, k3 = jax.random.split(key, 3)
    num_tables = len(cfg.engram_ngram_orders) * cfg.engram_num_heads
    d_engram = cfg.engram_dim
    d = cfg.d_model
    s = cfg.mhc_streams

    return {
        # Sparse O(1) lookup tables: (num_tables, table_size, head_dim)
        "tables": jax.random.normal(
            k1, (num_tables, cfg.engram_table_size, cfg.engram_head_dim), dtype=jnp.float32
        )
        * 0.02,
        # Per-branch key projections for mHC synergy: (S, d_engram, d_model)
        "w_k": jax.random.normal(k2, (s, d_engram, d), dtype=jnp.float32) * (d_engram ** -0.5),
        # Shared value projection: (d_engram, d_model) — gentle initial scale
        "w_v": jax.random.normal(k3, (d_engram, d), dtype=jnp.float32) * (0.25 * (d_engram ** -0.5)),
        "q_norm_w": jnp.ones((s, d), dtype=jnp.float32),
        "k_norm_w": jnp.ones((s, d), dtype=jnp.float32),
        "conv_norm_w": jnp.ones((d,), dtype=jnp.float32),
        # Causal depthwise Conv1D kernel: (kernel_size, d_model), zero-init for smooth start
        "conv_w": jnp.zeros((cfg.engram_conv_kernel, d), dtype=jnp.float32),
    }


def _causal_depthwise_conv1d(u: jax.Array, kernel: jax.Array) -> jax.Array:
    """Strictly causal depthwise 1D convolution along sequence axis T.

    Args:
        u: shape (N, T, D)
        kernel: shape (K, D)
    Returns:
        out: shape (N, T, D)
    """
    k_size, d = kernel.shape
    # Left-pad by (k_size - 1) so output at time t depends ONLY on [t - k_size + 1 .. t]
    u_pad = jnp.pad(u, ((0, 0), (k_size - 1, 0), (0, 0)))
    # jax.lax.conv_general_dilated with feature_group_count=D:
    # lhs: (N, T, D) -> NWC, rhs: (K, 1, D) -> WIO
    rhs = kernel[:, None, :].astype(u.dtype)
    return jax.lax.conv_general_dilated(
        lhs=u_pad,
        rhs=rhs,
        window_strides=(1,),
        padding="VALID",
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=d,
    )


def engram_forward(
    params: dict[str, jax.Array],
    h_streams: jax.Array,
    hash_indices: jax.Array,
    cfg: ModelConfig,
) -> jax.Array:
    """Inject context-gated static N-gram memory into h_streams of shape (B, T, S, D)."""
    b, t, s, d = h_streams.shape
    dtype = cfg.compute_dtype
    tables = params["tables"].astype(dtype)  # (num_tables, table_size, head_dim)

    # Vectorized O(1) lookup across all (order, head) tables
    # retrieved: (num_tables, B, T, head_dim) -> (B, T, num_tables * head_dim)
    retrieved = jax.vmap(lambda tbl, idx: tbl[idx], in_axes=(0, 0))(tables, hash_indices)
    e_t = jnp.transpose(retrieved, (1, 2, 0, 3)).reshape(b, t, cfg.engram_dim)

    # Shared value projection + per-stream key projections (mHC multi-branch trust gating)
    v_t = jnp.matmul(e_t, params["w_v"].astype(dtype))  # (B, T, D)
    k_streams = jnp.einsum("bte,sed->btsd", e_t, params["w_k"].astype(dtype))  # (B, T, S, D)

    # Context-aware scalar gate per (B, T, S) using RMSNorm(h) . RMSNorm(k) / sqrt(D)
    q_norm = rms_norm(h_streams, params["q_norm_w"][None, None, :, :]).astype(jnp.float32)
    k_norm = rms_norm(k_streams, params["k_norm_w"][None, None, :, :]).astype(jnp.float32)
    dot = jnp.sum(q_norm * k_norm, axis=-1, keepdims=True) * (d ** -0.5)
    alpha = jax.nn.sigmoid(dot).astype(dtype)  # (B, T, S, 1)

    u = alpha * v_t[:, :, None, :]  # (B, T, S, D)

    # Local causal Depthwise Conv1D refinement per stream
    u_flat = jnp.transpose(u, (0, 2, 1, 3)).reshape(b * s, t, d)
    u_norm = rms_norm(u_flat, params["conv_norm_w"]).astype(dtype)
    conv_out = _causal_depthwise_conv1d(u_norm, params["conv_w"])
    y_flat = jax.nn.silu(conv_out) + u_flat
    y = jnp.transpose(y_flat.reshape(b, s, t, d), (0, 2, 1, 3))

    return h_streams + y
