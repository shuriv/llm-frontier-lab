"""One-command 150M Equal-FLOPs Scaling Ladder runner for 24 GB GPUs (e.g. ModelScope A10) or TPUs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jax

from track_a.config import load_config
from track_a.train import apply_step_override, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 150M Equal-FLOPs Scaling Ladder on GPU/TPU.")
    parser.add_argument("--steps", type=int, default=400, help="Steps per 150M config (400 = 26.2M tokens).")
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size per device (8 fits 24GB VRAM).")
    parser.add_argument("--output-dir", type=str, default="runs_150m")
    parser.add_argument("--cache-dir", type=str, default="/tmp/track_a_data_cache")
    parser.add_argument(
        "--hf-mirror",
        action="store_true",
        help="Use hf-mirror.com instead of huggingface.co (useful inside mainland China / ModelScope).",
    )
    args = parser.parse_args()

    devices = jax.devices()
    n_dev = len(devices)
    platform = devices[0].platform
    print(f"JAX {jax.__version__} | Devices ({n_dev}): {devices}")
    if platform == "cpu":
        raise SystemExit("JAX is running on CPU! Install CUDA JAX first: pip install -U 'jax[cuda12]'")

    global_batch = 64
    micro_batch = min(global_batch, args.batch_size * n_dev)
    grad_accum = max(1, global_batch // micro_batch)

    configs = [
        "configs/baseline_150m.yaml",
        "configs/ablation_150m_muonh.yaml",
        "configs/ablation_150m_mhc_engram.yaml",
    ]

    results = []
    for rel_cfg in configs:
        cfg = load_config(ROOT / rel_cfg)
        apply_step_override(cfg, args.steps)
        cfg.optim.warmup_steps = max(20, args.steps // 10)
        cfg.optim.decay_steps = max(40, args.steps // 5)
        cfg.train.eval_every = max(40, args.steps // 5)
        cfg.train.eval_batches = 8
        cfg.train.log_every = max(10, args.steps // 20)
        cfg.train.save_every = 0
        cfg.train.output_dir = args.output_dir
        cfg.data.cache_dir = args.cache_dir
        cfg.train.batch_size = micro_batch
        cfg.train.grad_accum_steps = grad_accum
        cfg.model.remat = True

        if args.hf_mirror:
            cfg.data.parquet_url = cfg.data.parquet_url.replace("https://huggingface.co", "https://hf-mirror.com")

        results.append(run_training(cfg))

    print("\n=== 150M Equal-FLOPs Scaling Summary ===")
    print("| Run | Active Backbone | Engram O(1) | Val Loss | Val BPB | Tok/s | Spikes |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        p, m = r["params"], r["final_metrics"]
        print(
            f"| `{r['run_name']}` | {p['active_backbone_params']:,} | {p['engram_table_params']:,} | "
            f"{m.get('val_loss', 0):.4f} | {m.get('val_bpb', 0):.4f} | {m.get('tok_per_sec', 0):,.0f} | {r['total_spikes']} |"
        )

    out_png = str(Path(args.output_dir) / "scaling_150m.png")
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts" / "plot_scaling_ladder.py"),
            "--runs-dirs",
            args.output_dir,
            "--out",
            out_png,
        ]
    )
    print(f"\nDone! Plot saved to: {os.path.abspath(out_png)}")


if __name__ == "__main__":
    main()
