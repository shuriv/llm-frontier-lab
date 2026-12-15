"""SPMD Pure-JAX trainer supporting both local CPU and Kaggle TPU v5e-8 (8 chips)."""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .config import ExperimentConfig, load_config, summarize_params
from .data import build_data_iterators
from .model import compute_loss_and_metrics, init_model_params
from .optim import create_optimizer


def save_checkpoint(path: Path, params: dict[str, Any], step: int, cfg: ExperimentConfig) -> None:
    """Save portable numpy checkpoint (loads identically on CPU, GPU, or TPU)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    arrays = {
        ".".join(str(getattr(k, "key", k)) for k in key_path): np.asarray(jax.device_get(val))
        for key_path, val in flat_leaves
    }
    np.savez(path, **arrays)
    del arrays
    gc.collect()
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps({"step": step, "config": asdict(cfg)}, indent=2, default=str),
        encoding="utf-8",
    )


def make_train_and_eval_steps(
    cfg: ExperimentConfig,
    tx: optax.GradientTransformation,
    mesh: Mesh,
):
    """Compile SPMD train_step and eval_step with replicated params and data-sharded batches."""
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))

    def _loss_fn(params, x, y):
        return compute_loss_and_metrics(
            params, x, y, cfg.model, bytes_per_token=cfg.data.bytes_per_token
        )

    def _train_step(params, opt_state, x_micro, y_micro):
        """x_micro, y_micro have shape (grad_accum_steps, batch_size, seq_len)."""
        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

        def _accum_body(carry, xy):
            acc_grads, acc_metrics = carry
            x, y = xy
            (_, metrics), grads = grad_fn(params, x, y)
            acc_grads = jax.tree_util.tree_map(jnp.add, acc_grads, grads)
            acc_metrics = jax.tree_util.tree_map(jnp.add, acc_metrics, metrics)
            return (acc_grads, acc_metrics), None

        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
        init_metrics = {
            "loss": jnp.array(0.0, dtype=jnp.float32),
            "bpb": jnp.array(0.0, dtype=jnp.float32),
            "total_loss": jnp.array(0.0, dtype=jnp.float32),
        }
        if cfg.model.mtp_steps > 0:
            init_metrics["mtp_loss"] = jnp.array(0.0, dtype=jnp.float32)

        (sum_grads, sum_metrics), _ = jax.lax.scan(
            _accum_body, (zero_grads, init_metrics), (x_micro, y_micro)
        )
        inv_accum = 1.0 / cfg.train.grad_accum_steps
        grads = jax.tree_util.tree_map(lambda g: g * inv_accum, sum_grads)
        metrics = jax.tree_util.tree_map(lambda m: m * inv_accum, sum_metrics)

        grad_norm = optax.global_norm(grads)
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        metrics["grad_norm"] = grad_norm
        return new_params, new_opt_state, metrics

    def _eval_step(params, x, y):
        _, metrics = _loss_fn(params, x, y)
        return metrics

    # Input sharding: microbatch dim replicated, batch dim sharded across devices
    micro_sharding = NamedSharding(mesh, P(None, "data"))

    train_step = jax.jit(
        _train_step,
        in_shardings=(replicated, replicated, micro_sharding, micro_sharding),
        out_shardings=(replicated, replicated, replicated),
        donate_argnums=(0, 1),
    )
    eval_step = jax.jit(
        _eval_step,
        in_shardings=(replicated, data_sharding, data_sharding),
        out_shardings=replicated,
    )
    return train_step, eval_step, replicated, data_sharding, micro_sharding


def run_training(cfg: ExperimentConfig) -> dict[str, Any]:
    devices = jax.devices()
    n_devices = len(devices)
    if cfg.train.batch_size % n_devices != 0:
        raise ValueError(
            f"batch_size ({cfg.train.batch_size}) must be divisible by number of JAX devices ({n_devices})"
        )

    mesh = Mesh(np.array(devices), axis_names=("data",))
    replicated = NamedSharding(mesh, P())

    run_dir = Path(cfg.train.output_dir) / cfg.train.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    key = jax.random.PRNGKey(cfg.train.seed)
    params = init_model_params(key, cfg.model)
    summary = summarize_params(params, cfg.model)
    tx, opt_counts = create_optimizer(params, cfg.optim, total_steps=cfg.train.total_steps)
    opt_state = tx.init(params)

    # Replicate params and optimizer state across all chips (1 CPU locally or 8 TPU v5e chips on Kaggle)
    params = jax.device_put(params, replicated)
    opt_state = jax.device_put(opt_state, replicated)

    train_step, eval_step, _, data_sharding, micro_sharding = make_train_and_eval_steps(cfg, tx, mesh)
    train_it, val_it = build_data_iterators(
        cfg.data,
        cfg.model,
        cfg.train.batch_size,
        seed=cfg.train.seed,
        eval_batches=cfg.train.eval_batches,
    )

    tokens_per_step = cfg.train.batch_size * cfg.train.grad_accum_steps * cfg.model.max_seq_len
    print(f"=== Run: {cfg.train.run_name} | Devices: {n_devices} ({devices[0].platform}) ===")
    print(
        f"Params: active_backbone={summary['active_backbone_params']:,} | "
        f"embed={summary['embedding_params']:,} | engram_tables={summary['engram_table_params']:,} | "
        f"total={summary['total_params']:,}"
    )
    print(
        f"Depth: unique={summary['unique_layers']}, effective={summary['effective_depth']} | "
        f"mHC streams={cfg.model.mhc_streams} | Engram={cfg.model.use_engram} | "
        f"MuonH={cfg.optim.use_muonh} ({opt_counts}) | tokens/step={tokens_per_step:,}"
    )

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    prev_loss: float | None = None
    spike_count = 0

    with open(log_path, "w", encoding="utf-8") as log_f:
        for step in range(1, cfg.train.total_steps + 1):
            xs, ys = [], []
            for _ in range(cfg.train.grad_accum_steps):
                bx, by = next(train_it)
                xs.append(bx)
                ys.append(by)
            x_micro = jax.device_put(np.stack(xs, axis=0), micro_sharding)
            y_micro = jax.device_put(np.stack(ys, axis=0), micro_sharding)

            step_t0 = time.perf_counter()
            params, opt_state, metrics = train_step(params, opt_state, x_micro, y_micro)
            # Block only on logging/eval steps so TPU pipeline stays saturated
            is_log = (step == 1) or (step % cfg.train.log_every == 0) or (step == cfg.train.total_steps)
            is_eval = (step % cfg.train.eval_every == 0) or (step == cfg.train.total_steps)

            if is_log or is_eval:
                m_host = {k: float(jax.device_get(v)) for k, v in metrics.items()}
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                step_dt = max(time.perf_counter() - step_t0, 1e-6)
                tokens_seen = step * tokens_per_step
                flops_seen = tokens_seen * summary["est_train_flops_per_token"]

                if prev_loss is not None and (m_host["loss"] - prev_loss) > 0.5:
                    spike_count += 1
                prev_loss = m_host["loss"]

                record: dict[str, Any] = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "flops_seen": flops_seen,
                    "train_loss": m_host["loss"],
                    "train_bpb": m_host["bpb"],
                    "grad_norm": m_host["grad_norm"],
                    "tok_per_sec": tokens_seen / elapsed,
                    "step_ms": step_dt * 1000.0,
                    "spikes": spike_count,
                }
                if "mtp_loss" in m_host:
                    record["train_mtp_loss"] = m_host["mtp_loss"]

                if is_eval:
                    val_losses = []
                    val_bpbs = []
                    for _ in range(cfg.train.eval_batches):
                        vx, vy = next(val_it)
                        vm = eval_step(
                            params,
                            jax.device_put(vx, data_sharding),
                            jax.device_put(vy, data_sharding),
                        )
                        val_losses.append(float(jax.device_get(vm["loss"])))
                        val_bpbs.append(float(jax.device_get(vm["bpb"])))
                    record["val_loss"] = float(np.mean(val_losses))
                    record["val_bpb"] = float(np.mean(val_bpbs))

                log_f.write(json.dumps(record) + "\n")
                log_f.flush()
                history.append(record)

                val_str = (
                    f" | val_loss={record['val_loss']:.4f} val_bpb={record['val_bpb']:.4f}"
                    if "val_loss" in record
                    else ""
                )
                print(
                    f"[step {step:5d}/{cfg.train.total_steps}] "
                    f"loss={record['train_loss']:.4f} bpb={record['train_bpb']:.4f} "
                    f"gnorm={record['grad_norm']:.3f} tok/s={record['tok_per_sec']:,.0f}{val_str}"
                )

            if cfg.train.save_every > 0 and (step % cfg.train.save_every == 0 or step == cfg.train.total_steps):
                save_checkpoint(run_dir / f"ckpt_step_{step}.npz", params, step, cfg)

    final_summary = {
        "run_name": cfg.train.run_name,
        "params": summary,
        "final_metrics": history[-1] if history else {},
        "total_spikes": spike_count,
    }
    (run_dir / "summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    # Explicitly release device buffers & XLA executable caches before next ablation run
    del params, opt_state, train_step, eval_step, train_it, val_it
    jax.clear_caches()
    gc.collect()
    return final_summary


def apply_step_override(cfg: ExperimentConfig, new_total_steps: int) -> None:
    """Proportionally rescale WSD schedule and eval/log cadence when overriding total_steps."""
    orig = max(cfg.train.total_steps, 1)
    ratio = new_total_steps / orig
    cfg.train.total_steps = new_total_steps
    cfg.optim.warmup_steps = max(1, min(new_total_steps // 4, int(round(cfg.optim.warmup_steps * ratio))))
    cfg.optim.decay_steps = max(1, min(new_total_steps // 3, int(round(cfg.optim.decay_steps * ratio))))
    cfg.train.eval_every = max(10, min(cfg.train.eval_every, max(new_total_steps // 5, 1)))
    cfg.train.log_every = max(1, min(cfg.train.log_every, max(new_total_steps // 20, 1)))
    if cfg.train.save_every > 0:
        cfg.train.save_every = max(new_total_steps // 2, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a modular JAX Track A model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--total-steps", type=int, default=None, help="Optional override for total_steps.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional override for run_name.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.total_steps is not None:
        apply_step_override(cfg, args.total_steps)
    if args.run_name is not None:
        cfg.train.run_name = args.run_name

    run_training(cfg)


if __name__ == "__main__":
    main()
