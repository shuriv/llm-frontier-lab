"""Generate publication-grade comparison charts from Track A JSONL metric logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_run_metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics.jsonl in {run_dir}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Track A ablation curves for grant/paper reports.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Directory containing run subfolders.")
    parser.add_argument("--runs", nargs="*", default=None, help="Specific run names to include (default: all).")
    parser.add_argument("--out", type=str, default="runs/ablation_comparison.png", help="Output PNG path.")
    args = parser.parse_args()

    runs_root = Path(args.runs_dir)
    if args.runs:
        run_dirs = [runs_root / r for r in args.runs]
    else:
        run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir() and (p / "metrics.jsonl").exists())

    if not run_dirs:
        raise SystemExit(f"No runs with metrics.jsonl found under {runs_root}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    ax_val_flops, ax_train, ax_gnorm = axes

    for rdir in run_dirs:
        rows = load_run_metrics(rdir)
        label = rdir.name

        steps = [r["step"] for r in rows]
        train_bpb = [r["train_bpb"] for r in rows]
        gnorms = [r["grad_norm"] for r in rows]

        val_rows = [r for r in rows if "val_bpb" in r]
        if val_rows:
            val_flops = [r["flops_seen"] for r in val_rows]
            val_bpb = [r["val_bpb"] for r in val_rows]
            ax_val_flops.plot(val_flops, val_bpb, marker="o", linewidth=2.0, label=label)

        ax_train.plot(steps, train_bpb, linewidth=1.6, alpha=0.9, label=label)
        ax_gnorm.plot(steps, gnorms, linewidth=1.3, alpha=0.85, label=label)

    ax_val_flops.set_title("Validation BPB vs Compute (FLOPs)")
    ax_val_flops.set_xlabel("Estimated Training FLOPs")
    ax_val_flops.set_ylabel("Validation Bits-per-Byte (lower = better)")
    ax_val_flops.set_xscale("log")
    ax_val_flops.grid(True, alpha=0.3)
    ax_val_flops.legend(fontsize=8)

    ax_train.set_title("Training BPB Trajectory")
    ax_train.set_xlabel("Optimizer Step")
    ax_train.set_ylabel("Train Bits-per-Byte")
    ax_train.grid(True, alpha=0.3)
    ax_train.legend(fontsize=8)

    ax_gnorm.set_title("Gradient Norm Stability (Spike Check)")
    ax_gnorm.set_xlabel("Optimizer Step")
    ax_gnorm.set_ylabel("Global Grad Norm")
    ax_gnorm.grid(True, alpha=0.3)
    ax_gnorm.legend(fontsize=8)

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    print(f"Saved comparison plot to {out_path}")


if __name__ == "__main__":
    main()
