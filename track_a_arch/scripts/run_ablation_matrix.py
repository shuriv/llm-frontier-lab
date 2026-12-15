"""Run a sequence of ablation YAML configs and print a clean Markdown summary table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from track_a.config import load_config
from track_a.train import apply_step_override, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled Track A ablation configs.")
    parser.add_argument("configs", nargs="+", help="List of YAML config paths to run sequentially.")
    parser.add_argument("--total-steps", type=int, default=None, help="Optional step override for all runs.")
    args = parser.parse_args()

    results = []
    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        if args.total_steps is not None:
            apply_step_override(cfg, args.total_steps)
        summary = run_training(cfg)
        results.append(summary)

    print("\n### Ablation Summary\n")
    print("| Run | Active Backbone | Engram O(1) | Eff. Depth | Val Loss | Val BPB | Spikes |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for res in results:
        p = res["params"]
        m = res["final_metrics"]
        print(
            f"| `{res['run_name']}` | {p['active_backbone_params']:,} | "
            f"{p['engram_table_params']:,} | {p['effective_depth']} | "
            f"{m.get('val_loss', float('nan')):.4f} | {m.get('val_bpb', float('nan')):.4f} | "
            f"{res['total_spikes']} |"
        )


if __name__ == "__main__":
    main()
