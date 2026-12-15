"""CLI: Slice raw multi-turn trajectories JSONL into capability-filtered RW-OPD prefixes JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from track_b.config import DataPipelineConfig
from track_b.data_pipeline import build_rw_opd_dataset, save_prefixes_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RW-OPD hybrid-thinking offline prefixes.")
    parser.add_argument("--input", type=str, required=True, help="Input trajectories JSONL.")
    parser.add_argument("--output", type=str, required=True, help="Output prefixes JSONL.")
    parser.add_argument("--teacher-min", type=float, default=0.8)
    parser.add_argument("--student-max", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    trajs = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                trajs.append(json.loads(line))

    cfg = DataPipelineConfig(
        teacher_min_score=args.teacher_min,
        student_max_score=args.student_max,
        seed=args.seed,
    )
    prefixes = build_rw_opd_dataset(trajs, cfg)
    save_prefixes_jsonl(prefixes, args.output)

    mode_counts = Counter(p.mode for p in prefixes)
    tag_counts = Counter(tag for p in prefixes for tag in p.tags)
    print(f"Prepared {len(prefixes)} RW-OPD prefixes from {len(trajs)} trajectories -> {args.output}")
    print(f"Modes: {dict(mode_counts)}")
    print(f"Targeted turn tags: {dict(tag_counts)}")


if __name__ == "__main__":
    main()
