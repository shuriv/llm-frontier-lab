"""Plot comparative 2x2 RLVR ablation curves across Vanilla GRPO, DAPO+Dr.GRPO+80/20, and SAPO+Tree-GRPO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load_metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _ema(vals: list[float], alpha: float = 0.35) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def plot_rlvr_ablation(runs_root: str | Path, output_png: str | Path) -> Path:
    root = Path(runs_root)
    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "metrics.jsonl").exists())
    palette = ["#DC2626", "#1D4ED8", "#047857", "#7C3AED", "#D97706"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    for idx, rdir in enumerate(run_dirs):
        rows = _load_metrics(rdir)
        if not rows:
            continue
        color = palette[idx % len(palette)]
        label = rdir.name
        steps = [r["step"] for r in rows]

        # 1) Full Anti-Cheat Pass Rate (EMA smoothed + faint raw)
        passes = [r["pass_rate"] * 100.0 for r in rows]
        axes[0, 0].plot(steps, passes, color=color, alpha=0.22, linewidth=1.0)
        axes[0, 0].plot(steps, _ema(passes), color=color, linewidth=2.2, label=label)

        # 2) Mean Generated Tokens (compute-budgeted overthinking control)
        toks = [r["mean_tokens"] for r in rows]
        axes[0, 1].plot(steps, _ema(toks), color=color, linewidth=2.2, label=label)

        # 3) Policy Entropy H_t (entropy collapse check)
        ents = [r["mean_entropy"] for r in rows]
        axes[1, 0].plot(steps, _ema(ents), color=color, linewidth=2.2, label=label)

        # 4) Global Grad Norm stability
        gnorms = [r["grad_norm"] for r in rows]
        axes[1, 1].plot(steps, gnorms, color=color, linewidth=1.8, label=label)

    axes[0, 0].set_title("Anti-Cheat Fuzz Pass Rate vs RL Step (EMA)", fontweight="bold")
    axes[0, 0].set_xlabel("Optimizer Step")
    axes[0, 0].set_ylabel("Full Fuzz Pass Rate (%)")
    axes[0, 0].set_ylim(-5, 105)

    axes[0, 1].set_title("Response Length Efficiency (Overthinking Control)", fontweight="bold")
    axes[0, 1].set_xlabel("Optimizer Step")
    axes[0, 1].set_ylabel("Mean Generated Tokens")

    axes[1, 0].set_title("Policy Token Entropy H_t (Collapse Check)", fontweight="bold")
    axes[1, 0].set_xlabel("Optimizer Step")
    axes[1, 0].set_ylabel("Mean Shannon Entropy (nats)")

    axes[1, 1].set_title("Gradient Norm Stability", fontweight="bold")
    axes[1, 1].set_xlabel("Optimizer Step")
    axes[1, 1].set_ylabel("Grad Norm")

    for ax in axes.flat:
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 3-arm RLVR ablation diagnostics")
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--out", type=str, default="rlvr_ablation.png")
    args = parser.parse_args()
    out = plot_rlvr_ablation(args.runs_dir, args.out)
    print(f"Saved RLVR ablation plot: {out}")


if __name__ == "__main__":
    main()
