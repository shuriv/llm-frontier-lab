"""MuonH (Muon + Hyperball), AdamW parameter routing, and WSD learning rate schedule."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from .config import OptimConfig


def wsd_schedule(
    peak_lr: float,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.1,
    decay_type: str = "cosine",
):
    """Warmup -> Stable Plateau -> Cooldown (WSD) schedule.

    Allows stopping or branching cleanly from any checkpoint on the stable plateau.
    """
    warmup = max(int(warmup_steps), 0)
    decay = max(int(decay_steps), 0)
    stable_end = max(warmup, int(total_steps) - decay)
    min_lr = peak_lr * min_lr_ratio

    def schedule(step: jax.Array | int) -> jax.Array:
        s = jnp.asarray(step, dtype=jnp.float32)

        # Phase 1: linear warmup [0, warmup)
        warm_lr = jnp.where(warmup > 0, peak_lr * (s + 1.0) / max(warmup, 1), peak_lr)

        # Phase 2: stable plateau [warmup, stable_end)
        # Phase 3: decay [stable_end, total_steps]
        decay_progress = jnp.clip((s - stable_end) / max(decay, 1), 0.0, 1.0)
        if decay_type == "linear":
            dec_lr = peak_lr - (peak_lr - min_lr) * decay_progress
        else:
            dec_lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + jnp.cos(jnp.pi * decay_progress))

        lr = jnp.where(s < warmup, warm_lr, jnp.where(s < stable_end, peak_lr, dec_lr))
        return lr

    return schedule


def newton_schulz_orthogonalize(
    g: jax.Array,
    steps: int = 5,
    eps: float = 1e-7,
) -> jax.Array:
    """5-step quintic Newton-Schulz orthogonalization (canonical Muon polar factor)."""
    assert g.ndim == 2, f"Newton-Schulz expects a 2D matrix, got shape {g.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    # Normalize spectral scale by Frobenius norm before iteration
    x = x / (jnp.linalg.norm(x) + eps)

    def _ns_step(mat: jax.Array, _: None) -> tuple[jax.Array, None]:
        gram = mat @ mat.T
        poly = b * gram + c * (gram @ gram)
        mat = a * mat + poly @ mat
        return mat, None

    x, _ = jax.lax.scan(_ns_step, x, None, length=steps)
    if transposed:
        x = x.T
    return x


class MuonHState(NamedTuple):
    count: jax.Array
    momentum: Any
    radii: Any


def muonh(
    learning_rate,
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    eps: float = 1e-8,
) -> optax.GradientTransformation:
    """MuonH (Muon + Hyperball) optimizer for 2D hidden weight matrices.

    Enforces exact fixed Frobenius norm R = ||W_0||_F on every step:
        W_{t+1} = R * Normalize(W_t - lr_t * R * Normalize(NS(m_t)))
    """
    lr_fn = learning_rate if callable(learning_rate) else (lambda _: learning_rate)

    def init_fn(params: Any) -> MuonHState:
        momentum = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)
        radii = jax.tree_util.tree_map(
            lambda p: jnp.maximum(jnp.linalg.norm(p.astype(jnp.float32)), jnp.array(eps, dtype=jnp.float32)),
            params,
        )
        return MuonHState(count=jnp.zeros([], dtype=jnp.int32), momentum=momentum, radii=radii)

    def update_fn(grads: Any, state: MuonHState, params: Any = None):
        if params is None:
            raise ValueError("MuonH requires `params` to be passed to optimizer.update(grads, state, params).")

        lr = jnp.asarray(lr_fn(state.count), dtype=jnp.float32)

        def _update_leaf(g: jax.Array, buf: jax.Array, p: jax.Array, radius: jax.Array):
            g_f32 = g.astype(jnp.float32)
            new_buf = beta * buf + g_f32
            m = (g_f32 + beta * new_buf) if nesterov else new_buf

            if p.ndim == 2:
                u = newton_schulz_orthogonalize(m, steps=ns_steps)
            else:
                u = m

            u_norm = jnp.linalg.norm(u)
            u_hat = u / (u_norm + eps)

            p_f32 = p.astype(jnp.float32)
            candidate = p_f32 - (lr * radius) * u_hat
            cand_norm = jnp.linalg.norm(candidate)
            p_next = radius * (candidate / (cand_norm + eps))
            delta = (p_next - p_f32).astype(p.dtype)
            return delta, new_buf

        leaves_g, treedef = jax.tree_util.tree_flatten(grads)
        leaves_b = jax.tree_util.tree_leaves(state.momentum)
        leaves_p = jax.tree_util.tree_leaves(params)
        leaves_r = jax.tree_util.tree_leaves(state.radii)

        deltas = []
        new_bufs = []
        for g, b, p, r in zip(leaves_g, leaves_b, leaves_p, leaves_r):
            d, nb = _update_leaf(g, b, p, r)
            deltas.append(d)
            new_bufs.append(nb)

        updates = jax.tree_util.tree_unflatten(treedef, deltas)
        new_state = MuonHState(
            count=state.count + 1,
            momentum=jax.tree_util.tree_unflatten(treedef, new_bufs),
            radii=state.radii,
        )
        return updates, new_state

    return optax.GradientTransformation(init_fn, update_fn)


_MUON_MATRIX_NAMES = {"wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down", "proj"}


def label_params_for_optimizer(params: Any, use_muonh: bool) -> Any:
    """Assign each parameter leaf to 'muonh', 'engram_tables', 'adamw_decay', or 'adamw_nodecay'."""
    def _label(path, leaf):
        keys = [str(getattr(k, "key", k)) for k in path]
        leaf_name = keys[-1] if keys else ""
        joined = ".".join(keys)

        # Sparse O(1) Engram lookup tables get their own elevated LR group (DeepSeek Engram recipe)
        if "engram" in joined and leaf_name == "tables":
            return "engram_tables"

        # 2D hidden-layer projection matrices go to MuonH
        if use_muonh and leaf.ndim == 2 and leaf_name in _MUON_MATRIX_NAMES and "mhc" not in joined:
            return "muonh"

        if leaf.ndim >= 2 and "wte" not in joined and "tables" not in joined and "mhc" not in joined:
            return "adamw_decay"
        return "adamw_nodecay"

    return jax.tree_util.tree_map_with_path(_label, params)


def create_optimizer(
    params: Any,
    cfg: OptimConfig,
    total_steps: int,
) -> tuple[optax.GradientTransformation, dict[str, int]]:
    """Build hybrid MuonH + AdamW (+ elevated-LR Engram tables) optimizer with WSD schedule."""
    adam_sched = wsd_schedule(
        peak_lr=cfg.adamw_lr,
        total_steps=total_steps,
        warmup_steps=cfg.warmup_steps,
        decay_steps=cfg.decay_steps,
        min_lr_ratio=cfg.min_lr_ratio,
        decay_type=cfg.decay_type,
    )
    engram_sched = wsd_schedule(
        peak_lr=cfg.adamw_lr * cfg.engram_lr_mult,
        total_steps=total_steps,
        warmup_steps=cfg.warmup_steps,
        decay_steps=cfg.decay_steps,
        min_lr_ratio=cfg.min_lr_ratio,
        decay_type=cfg.decay_type,
    )
    muon_sched = wsd_schedule(
        peak_lr=cfg.muon_lr,
        total_steps=total_steps,
        warmup_steps=cfg.warmup_steps,
        decay_steps=cfg.decay_steps,
        min_lr_ratio=cfg.min_lr_ratio,
        decay_type=cfg.decay_type,
    )

    labels = label_params_for_optimizer(params, use_muonh=cfg.use_muonh)
    counts = {"muonh": 0, "engram_tables": 0, "adamw_decay": 0, "adamw_nodecay": 0}
    for lbl in jax.tree_util.tree_leaves(labels):
        counts[lbl] += 1

    transforms = {
        "muonh": muonh(
            learning_rate=muon_sched,
            beta=cfg.muon_beta,
            nesterov=cfg.muon_nesterov,
            ns_steps=cfg.muon_ns_steps,
        ),
        "engram_tables": optax.adamw(
            learning_rate=engram_sched,
            b1=cfg.adamw_b1,
            b2=cfg.adamw_b2,
            eps=cfg.adamw_eps,
            weight_decay=0.0,
        ),
        "adamw_decay": optax.adamw(
            learning_rate=adam_sched,
            b1=cfg.adamw_b1,
            b2=cfg.adamw_b2,
            eps=cfg.adamw_eps,
            weight_decay=cfg.weight_decay,
        ),
        "adamw_nodecay": optax.adamw(
            learning_rate=adam_sched,
            b1=cfg.adamw_b1,
            b2=cfg.adamw_b2,
            eps=cfg.adamw_eps,
            weight_decay=0.0,
        ),
    }

    tx = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.multi_transform(transforms, labels),
    )
    return tx, counts
