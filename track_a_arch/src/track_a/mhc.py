"""DeepSeek Manifold-Constrained Hyper-Connections (mHC) in Pure JAX.

Projects residual stream mixing matrices H_res onto the Birkhoff polytope
(doubly stochastic matrices: non-negative entries, all rows and columns sum to 1)
via log-space Sinkhorn-Knopp iterations, preserving identity-like signal norms
across arbitrary network depth.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .layers import rms_norm


def sinkhorn_knopp(logits: jax.Array, num_iters: int = 20) -> jax.Array:
    """Project arbitrary (..., S, S) logits onto the Birkhoff polytope in float32.

    Log-space Sinkhorn-Knopp avoids exp underflow/overflow and supports exact
    reverse-mode differentiation via jax.lax.scan.
    """
    log_m = logits.astype(jnp.float32)

    def _step(carry: jax.Array, _: None) -> tuple[jax.Array, None]:
        carry = carry - jax.scipy.special.logsumexp(carry, axis=-1, keepdims=True)
        carry = carry - jax.scipy.special.logsumexp(carry, axis=-2, keepdims=True)
        return carry, None

    log_m, _ = jax.lax.scan(_step, log_m, None, length=num_iters)
    return jnp.exp(log_m)


def init_mhc_params(
    key: jax.Array,
    d_model: int,
    num_streams: int,
) -> dict[str, jax.Array]:
    """Initialize one mHC routing unit near the exact identity mapping."""
    k1, k2, k3 = jax.random.split(key, 3)
    flat_dim = num_streams * d_model
    proj_std = 1e-3

    # sigmoid(b_pre) = 1 / num_streams so initial pre-mix averages all streams evenly
    if num_streams > 1:
        b_pre_val = -math.log(num_streams - 1.0)
    else:
        b_pre_val = 4.0

    # Diagonal-dominant b_res so Sinkhorn-Knopp starts very close to I_S while keeping gradients alive
    b_res = 4.0 * jnp.eye(num_streams, dtype=jnp.float32)

    return {
        "norm_w": jnp.ones((flat_dim,), dtype=jnp.float32),
        "phi_pre": jax.random.normal(k1, (flat_dim, num_streams), dtype=jnp.float32) * proj_std,
        "phi_post": jax.random.normal(k2, (flat_dim, num_streams), dtype=jnp.float32) * proj_std,
        "phi_res": jax.random.normal(k3, (flat_dim, num_streams * num_streams), dtype=jnp.float32) * proj_std,
        "alpha_pre": jnp.array(0.01, dtype=jnp.float32),
        "alpha_post": jnp.array(0.01, dtype=jnp.float32),
        "alpha_res": jnp.array(0.01, dtype=jnp.float32),
        "b_pre": jnp.full((num_streams,), b_pre_val, dtype=jnp.float32),
        "b_post": jnp.zeros((num_streams,), dtype=jnp.float32),  # 2 * sigmoid(0) = 1.0
        "b_res": b_res,
    }


def compute_mhc_matrices(
    params: dict[str, jax.Array],
    x_streams: jax.Array,
    num_streams: int,
    sinkhorn_iters: int = 20,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute non-negative H_pre, H_post, and doubly stochastic H_res.

    Args:
        x_streams: shape (B, T, S, D)
    Returns:
        h_pre:  (B, T, S) in (0, 1)
        h_post: (B, T, S) in (0, 2)
        h_res:  (B, T, S, S) doubly stochastic (Birkhoff polytope)
    """
    b, t, s, d = x_streams.shape
    x_flat = x_streams.reshape(b, t, s * d)
    x_norm = rms_norm(x_flat, params["norm_w"]).astype(jnp.float32)

    pre_logits = params["alpha_pre"] * jnp.matmul(x_norm, params["phi_pre"]) + params["b_pre"]
    post_logits = params["alpha_post"] * jnp.matmul(x_norm, params["phi_post"]) + params["b_post"]
    res_logits = (
        params["alpha_res"] * jnp.matmul(x_norm, params["phi_res"]).reshape(b, t, s, s)
        + params["b_res"][None, None, :, :]
    )

    h_pre = jax.nn.sigmoid(pre_logits)
    h_post = 2.0 * jax.nn.sigmoid(post_logits)
    h_res = sinkhorn_knopp(res_logits, num_iters=sinkhorn_iters)
    return h_pre, h_post, h_res


def mhc_apply_sublayer(
    mhc_params: dict[str, jax.Array],
    x_streams: jax.Array,
    sublayer_fn,
    num_streams: int,
    sinkhorn_iters: int = 20,
) -> jax.Array:
    """Wrap any single-stream sublayer (B, T, D) -> (B, T, D) with mHC routing."""
    dtype = x_streams.dtype
    h_pre, h_post, h_res = compute_mhc_matrices(
        mhc_params, x_streams, num_streams=num_streams, sinkhorn_iters=sinkhorn_iters
    )
    sub_in = jnp.einsum("bts,btsd->btd", h_pre.astype(dtype), x_streams)
    sub_out = sublayer_fn(sub_in).astype(dtype)

    res_mix = jnp.einsum("btij,btjd->btid", h_res.astype(dtype), x_streams)
    post_add = jnp.einsum("bts,btd->btsd", h_post.astype(dtype), sub_out)
    return res_mix + post_add
