"""Cross-scale Scaling Ladder plotter (50M + 150M Pareto frontier: Val BPB vs Compute FLOPs)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _load_metrics(run_dir: Path) -> list[dict]:
    rows = []
    with open(run_dir / "metrics.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _family_style(name: str) -> tuple[str, str]:
    low = name.lower()
    if "mhc_engram" in low or "full" in low:
        return "#ff7f0e", "MuonH + mHC + Engram"
    if "mhc" in low:
        return "#1f77b4", "MuonH + mHC"
    if "muonh" in low:
        return "#2ca02c", "MuonH"
    return "#d62728", "Baseline (AdamW)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 50M -> 150M scaling ladder curves.")
    parser.add_argument(
        "--runs-dirs",
        nargs="+",
        required=True,
        help="One or more run directories (e.g., runs_round2 runs_150m).",
    )
    parser.add_argument("--out", type=str, default="runs/scaling_ladder.png")
    args = parser.parse_args()

    all_runs: list[tuple[str, list[dict]]] = []
    for d in args.runs_dirs:
        root = Path(d)
        if not root.exists():
            continue
        for sub in sorted(p for p in root.iterdir() if p.is_dir() and (p / "metrics.jsonl").exists()):
            all_runs.append((sub.name, _load_metrics(sub)))

    if not all_runs:
        raise SystemExit("No runs found in provided --runs-dirs")

    fig, (ax_flops, ax_tokens, ax_gnorm) = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    for name, rows in all_runs:
        color, _ = _family_style(name)
        is_150m = "150m" in name.lower()
        ls = "-" if is_150m else "--"
        lw = 2.4 if is_150m else 1.8
        marker = "s" if is_150m else "o"

        val_rows = [r for r in rows if "val_bpb" in r]
        if val_rows:
            ax_flops.plot(
                [r["flops_seen"] for r in val_rows],
                [r["val_bpb"] for r in val_rows],
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker=marker,
                markersize=5,
                label=name,
            )
            ax_tokens.plot(
                [r["tokens_seen"] / 1e6 for r in val_rows],
                [r["val_bpb"] for r in val_rows],
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker=marker,
                markersize=5,
                label=name,
            )

        ax_gnorm.plot(
            [r["step"] for r in rows],
            [r["grad_norm"] for r in rows],
            color=color,
            linestyle=ls,
            linewidth=1.4,
            alpha=0.85,
            label=name,
        )

    ax_flops.set_title("Scaling Ladder: Val BPB vs FLOPs")
    ax_flops.set_xlabel("Estimated Training FLOPs (log scale)")
    ax_flops.set_ylabel("Validation Bits-per-Byte (lower = better)")
    ax_flops.set_xscale("log")
    ax_flops.grid(True, alpha=0.3)
    ax_flops.legend(fontsize=8)

    ax_tokens.set_title("Token Efficiency: Val BPB vs Tokens")
    ax_tokens.set_xlabel("Tokens Seen (Millions)")
    ax_tokens.set_ylabel("Validation Bits-per-Byte")
    ax_tokens.grid(True, alpha=0.3)
    ax_tokens.legend(fontsize=8)

    ax_gnorm.set_title("Gradient Norm Stability")
    ax_gnorm.set_xlabel("Optimizer Step")
    ax_gnorm.set_ylabel("Global Grad Norm")
    ax_gnorm.grid(True, alpha=0.3)
    ax_gnorm.legend(fontsize=8)

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    print(f"Saved scaling ladder plot to {out_path}")


if __name__ == "__main__":
    main()
