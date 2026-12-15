"""Comprehensive mathematical & integration test suite for Track A JAX architecture."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from track_a.config import ModelConfig, OptimConfig, summarize_params
from track_a.data import synthetic_batch_iterator
from track_a.engram import compute_ngram_hash_indices, engram_forward, init_engram_params
from track_a.mhc import compute_mhc_matrices, init_mhc_params, sinkhorn_knopp
from track_a.model import compute_loss_and_metrics, forward_model, init_model_params
from track_a.optim import create_optimizer, newton_schulz_orthogonalize, wsd_schedule


def test_sinkhorn_birkhoff_polytope_invariants():
    """H_res must be strictly non-negative, doubly stochastic, with spectral norm <= 1."""
    key = jax.random.PRNGKey(0)
    # 1) Realistic mHC logit spread with default 20 Sinkhorn-Knopp iterations
    logits = jax.random.normal(key, (3, 16, 4, 4)) * 1.2
    h_res = sinkhorn_knopp(logits, num_iters=20)

    assert jnp.all(h_res >= 0.0)
    row_sums = jnp.sum(h_res, axis=-1)
    col_sums = jnp.sum(h_res, axis=-2)
    np.testing.assert_allclose(row_sums, jnp.ones_like(row_sums), atol=5e-4)
    np.testing.assert_allclose(col_sums, jnp.ones_like(col_sums), atol=5e-4)

    # Birkhoff-von Neumann guarantee: max singular value <= 1.0
    sv = jnp.linalg.svd(h_res, compute_uv=False)
    assert float(jnp.max(sv)) <= 1.0 + 5e-4

    # 2) Extreme logit spread (exp dynamic range ~1e8) converges monotonically toward doubly stochastic
    extreme_logits = jax.random.normal(jax.random.PRNGKey(1), (2, 8, 4, 4)) * 3.0
    h_ext20 = sinkhorn_knopp(extreme_logits, num_iters=20)
    h_ext80 = sinkhorn_knopp(extreme_logits, num_iters=80)
    err20 = float(jnp.max(jnp.abs(jnp.sum(h_ext20, axis=-1) - 1.0)))
    err80 = float(jnp.max(jnp.abs(jnp.sum(h_ext80, axis=-1) - 1.0)))
    assert err80 < err20
    assert err80 < 1e-2
    np.testing.assert_allclose(jnp.sum(h_ext80, axis=-2), 1.0, atol=5e-4)
    assert float(jnp.max(jnp.linalg.svd(h_ext80, compute_uv=False))) <= 1.0 + 1e-2


def test_mhc_init_near_identity_and_nonnegative():
    key = jax.random.PRNGKey(1)
    mhc_p = init_mhc_params(key, d_model=32, num_streams=4)
    x = jax.random.normal(jax.random.PRNGKey(2), (2, 8, 4, 32))
    h_pre, h_post, h_res = compute_mhc_matrices(mhc_p, x, num_streams=4, sinkhorn_iters=20)

    assert jnp.all(h_pre >= 0.0)
    assert jnp.all(h_post >= 0.0)
    assert jnp.all(h_res >= 0.0)
    # Initial H_pre should average 4 streams evenly (~0.25 each -> sum ~1.0)
    np.testing.assert_allclose(jnp.sum(h_pre, axis=-1), 1.0, atol=5e-2)
    # Initial H_res should be strongly diagonal-dominant
    diag = jnp.diagonal(h_res, axis1=-2, axis2=-1)
    assert float(jnp.mean(diag)) > 0.85


def test_engram_strict_causality():
    """Perturbing future tokens t >= k must produce ZERO change in Engram outputs at t < k."""
    cfg = ModelConfig(
        vocab_size=256,
        max_seq_len=32,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        mhc_streams=4,
        use_engram=True,
        engram_ngram_orders=(2, 3),
        engram_num_heads=2,
        engram_head_dim=8,
        engram_table_size=257,
        engram_conv_kernel=4,
        dtype="float32",
    )
    key = jax.random.PRNGKey(3)
    k_p, k_h, k_t, k_c = jax.random.split(key, 4)
    p = init_engram_params(k_p, cfg)
    # Set non-zero Conv1D weights to explicitly test conv causality as well!
    p["conv_w"] = jax.random.normal(k_c, p["conv_w"].shape) * 0.5

    h = jax.random.normal(k_h, (2, 16, 4, 32))
    tok1 = jax.random.randint(k_t, (2, 16), 1, 200)
    tok2 = tok1.at[:, 9:].set(tok1[:, 9:] ^ 7)

    idx1 = compute_ngram_hash_indices(tok1, cfg.engram_ngram_orders, cfg.engram_num_heads, cfg.engram_table_size)
    idx2 = compute_ngram_hash_indices(tok2, cfg.engram_ngram_orders, cfg.engram_num_heads, cfg.engram_table_size)

    out1 = engram_forward(p, h, idx1, cfg)
    out2 = engram_forward(p, h, idx2, cfg)

    # Strictly identical for positions 0..8
    np.testing.assert_allclose(out1[:, :9], out2[:, :9], atol=1e-6)
    # Must actually differ at positions >= 9
    assert float(jnp.max(jnp.abs(out1[:, 9:] - out2[:, 9:]))) > 1e-5


@pytest.mark.parametrize("full_stack", [False, True])
def test_full_model_causality(full_stack: bool):
    """Changing token at position t_cut must not leak backward into logits[:, :t_cut]."""
    cfg = ModelConfig(
        vocab_size=128,
        max_seq_len=24,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        prelude_layers=2,
        core_layers=2,
        coda_layers=1,
        num_loops=2 if full_stack else 1,
        mhc_streams=4 if full_stack else 1,
        use_engram=full_stack,
        engram_layers=(1,),
        engram_table_size=131,
        engram_num_heads=2,
        engram_head_dim=8,
        mtp_steps=1 if full_stack else 0,
        dtype="float32",
    )
    params = init_model_params(jax.random.PRNGKey(10), cfg)
    tok1 = jax.random.randint(jax.random.PRNGKey(11), (2, 16), 1, 120)
    tok2 = tok1.at[:, 10:].set((tok1[:, 10:] + 17) % 120 + 1)

    with jax.default_matmul_precision("highest"):
        logits1 = forward_model(params, tok1, cfg)
        logits2 = forward_model(params, tok2, cfg)

    np.testing.assert_allclose(logits1[:, :10], logits2[:, :10], atol=1e-4)
    assert float(jnp.max(jnp.abs(logits1[:, 10:] - logits2[:, 10:]))) > 1e-4


def test_newton_schulz_and_muonh_hyperball_invariance():
    """Newton-Schulz produces near-orthogonal factor; MuonH keeps ||W_t||_F == ||W_0||_F."""
    with jax.default_matmul_precision("highest"):
        g = jax.random.normal(jax.random.PRNGKey(20), (32, 64))
        u = newton_schulz_orthogonalize(g, steps=5)
        gram = u @ u.T
        sv = jnp.linalg.svd(u, compute_uv=False)
        assert float(jnp.min(sv)) > 0.65
        assert float(jnp.max(sv)) < 1.35
        assert gram.shape == (32, 32)

    cfg = ModelConfig(
        vocab_size=128,
        max_seq_len=24,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        num_loops=2,
        mhc_streams=4,
        use_engram=True,
        engram_layers=(0,),
        engram_table_size=131,
        engram_num_heads=2,
        engram_head_dim=8,
        dtype="float32",
    )
    opt_cfg = OptimConfig(use_muonh=True, muon_lr=0.05, adamw_lr=0.005, warmup_steps=2, decay_steps=2)
    params = init_model_params(jax.random.PRNGKey(21), cfg)
    tx, counts = create_optimizer(params, opt_cfg, total_steps=10)
    assert counts["muonh"] > 0
    assert counts["engram_tables"] == 1

    # Record initial Frobenius radii for MuonH matrices
    init_radii = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        name = str(getattr(path[-1], "key", path[-1]))
        joined = ".".join(str(getattr(k, "key", k)) for k in path)
        if leaf.ndim == 2 and name in {"wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down", "proj"} and "mhc" not in joined:
            init_radii[joined] = float(jnp.linalg.norm(leaf))

    opt_state = tx.init(params)
    data_it = synthetic_batch_iterator(batch_size=4, seq_len=24, vocab_size=100, seed=7)

    @jax.jit
    def one_step(p, s, x_arr, y_arr):
        (_, _), grads = jax.value_and_grad(
            lambda pp: compute_loss_and_metrics(pp, x_arr, y_arr, cfg), has_aux=True
        )(p)
        updates, s = tx.update(grads, s, p)
        p = optax.apply_updates(p, updates)
        return p, s

    for _ in range(8):
        x, y = next(data_it)
        params, opt_state = one_step(params, opt_state, jnp.asarray(x), jnp.asarray(y))

    # Every MuonH matrix must remain strictly on its initial hypersphere R = ||W_0||_F
    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        joined = ".".join(str(getattr(k, "key", k)) for k in path)
        if joined in init_radii:
            np.testing.assert_allclose(float(jnp.linalg.norm(leaf)), init_radii[joined], rtol=1e-4, atol=1e-4)


def test_wsd_schedule_phases():
    sched = wsd_schedule(peak_lr=1e-2, total_steps=100, warmup_steps=10, decay_steps=20, min_lr_ratio=0.1)
    assert float(sched(0)) < float(sched(5)) < float(sched(9))
    # Stable plateau from step 10 to 79
    np.testing.assert_allclose(float(sched(10)), 1e-2, rtol=1e-6)
    np.testing.assert_allclose(float(sched(50)), 1e-2, rtol=1e-6)
    np.testing.assert_allclose(float(sched(79)), 1e-2, rtol=1e-6)
    # Cooldown finishes at min_lr = 1e-3
    assert float(sched(90)) < 1e-2
    np.testing.assert_allclose(float(sched(100)), 1e-3, rtol=1e-5)


def test_end_to_end_loss_decreases_and_all_gradients_flow():
    """Smoke test: Full Track A stack trains smoothly, all modules get non-zero grads, loss drops."""
    cfg = ModelConfig(
        vocab_size=128,
        max_seq_len=32,
        d_model=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        prelude_layers=2,
        core_layers=2,
        coda_layers=1,
        num_loops=2,
        mhc_streams=4,
        use_engram=True,
        engram_layers=(1,),
        engram_table_size=131,
        engram_num_heads=2,
        engram_head_dim=8,
        mtp_steps=1,
        mtp_loss_weight=0.1,
        dtype="float32",
    )
    opt_cfg = OptimConfig(use_muonh=True, muon_lr=0.04, adamw_lr=0.004, warmup_steps=3, decay_steps=5)
    params = init_model_params(jax.random.PRNGKey(99), cfg)
    summary = summarize_params(params, cfg)
    assert summary["engram_table_params"] > 0
    assert summary["mhc_params"] > 0
    assert summary["effective_depth"] == 7  # 2 + 2*2 + 1

    tx, _ = create_optimizer(params, opt_cfg, total_steps=20)
    opt_state = tx.init(params)

    # Fixed batch overfit check + gradient flow check across every component
    data_it = synthetic_batch_iterator(batch_size=4, seq_len=32, vocab_size=96, seed=123)
    x_fixed, y_fixed = next(data_it)
    x_j, y_j = jnp.asarray(x_fixed), jnp.asarray(y_fixed)

    @jax.jit
    def step_fn(p, s):
        (loss, metrics), grads = jax.value_and_grad(
            lambda pp: compute_loss_and_metrics(pp, x_j, y_j, cfg), has_aux=True
        )(p)
        updates, s = tx.update(grads, s, p)
        p = optax.apply_updates(p, updates)
        return p, s, loss, metrics, grads

    losses = []
    first_grads = None
    for step in range(18):
        params, opt_state, loss, metrics, grads = step_fn(params, opt_state)
        if step == 0:
            first_grads = grads
        loss_val = float(loss)
        assert np.isfinite(loss_val), f"Non-finite loss at step {step}"
        losses.append(loss_val)

    # Verify gradients are finite and key new components actually receive signal
    assert float(jnp.linalg.norm(first_grads["engram"]["layer_1"]["tables"])) > 0.0
    assert float(jnp.linalg.norm(first_grads["prelude"]["layer_0"]["mhc_attn"]["b_res"])) > 0.0
    assert float(jnp.linalg.norm(first_grads["loop"]["step_emb"])) > 0.0
    assert float(jnp.linalg.norm(first_grads["mtp"]["proj"])) > 0.0

    # Loss must meaningfully decrease
    assert losses[-1] < losses[0] - 0.5, f"Expected loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"
