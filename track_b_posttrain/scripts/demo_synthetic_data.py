"""Generate realistic multi-turn agentic trajectories (parallel tool calls, error recovery, loops)
and slice them into SFT + RW-OPD JSONL datasets for instant local or Kaggle smoke testing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from track_b.config import DataPipelineConfig
from track_b.data_pipeline import build_rw_opd_dataset, save_prefixes_jsonl


def make_demo_trajectories() -> list[dict]:
    return [
        {
            "id": "traj_parallel_code",
            "source": "demo_swe",
            "messages": [
                {"role": "system", "content": "You are a precise coding agent. Batch independent tool calls."},
                {"role": "user", "content": "Inspect config.py and tests/test_model.py in parallel, then summarize."},
                {
                    "role": "assistant",
                    "thinking": "Both files are independent; I should call read_file in parallel in a single turn.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "name": "read_file", "arguments": {"path": "src/config.py"}},
                        {"id": "c2", "name": "read_file", "arguments": {"path": "tests/test_model.py"}},
                    ],
                    "teacher_score": 0.95,
                    "student_score": 0.15,
                },
                {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "d_model = 512\nmhc_streams = 4"},
                {"role": "tool", "name": "read_file", "tool_call_id": "c2", "content": "assert mhc_streams == 4"},
                {
                    "role": "assistant",
                    "thinking": "Both files match: 4-stream mHC with d_model=512 is verified by the unit test.",
                    "content": "config.py configures d_model=512 with 4-stream mHC, matching tests/test_model.py.",
                    "teacher_score": 0.92,
                    "student_score": 0.18,
                },
            ],
        },
        {
            "id": "traj_error_and_loop_recovery",
            "source": "demo_terminal",
            "messages": [
                {"role": "user", "content": "Run unit tests and fix the missing import."},
                {
                    "role": "assistant",
                    "thinking": "Let me run pytest first.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "name": "run_shell", "arguments": {"cmd": "pytest"}}],
                    "teacher_score": 0.5,
                    "student_score": 0.5,  # filtered out by capability-aware sampling
                },
                {"role": "tool", "name": "run_shell", "tool_call_id": "c1", "content": "Error: ModuleNotFoundError: yaml"},
                {
                    "role": "assistant",
                    "thinking": "Trying pytest again.",
                    "content": "",
                    "tool_calls": [{"id": "c2", "name": "run_shell", "arguments": {"cmd": "pytest"}}],
                    "teacher_score": 0.1,
                    "student_score": 0.1,  # loop turn itself is NOT a gold teacher turn
                },
                {"role": "tool", "name": "run_shell", "tool_call_id": "c2", "content": "Error: ModuleNotFoundError: yaml"},
                {
                    "role": "assistant",
                    "thinking": "I repeated pytest twice and hit ModuleNotFoundError: yaml both times. Break the loop: install pyyaml and inspect requirements.txt in parallel.",
                    "content": "Installing pyyaml and checking requirements.txt to fix the missing dependency.",
                    "tool_calls": [
                        {"id": "c3", "name": "run_shell", "arguments": {"cmd": "pip install pyyaml"}},
                        {"id": "c4", "name": "read_file", "arguments": {"path": "requirements.txt"}},
                    ],
                    "teacher_score": 0.96,
                    "student_score": 0.10,  # kept! preserves inter-turn loop inside x_i!
                },
            ],
        },
        {
            "id": "traj_math_dual_mode",
            "source": "demo_math",
            "messages": [
                {"role": "user", "content": "Compute 17 * 23 and put the final integer in \\boxed{}."},
                {
                    "role": "assistant",
                    "thinking": "17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.",
                    "content": "The answer is \\boxed{391}.",
                    "teacher_score": 1.0,
                    "student_score": 0.05,
                },
            ],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create demo SFT + RW-OPD prefix datasets.")
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trajs = make_demo_trajectories()

    # Save raw multi-turn trajectories (usable for SFT as well)
    sft_path = out_dir / "sft_train.jsonl"
    with open(sft_path, "w", encoding="utf-8") as f:
        for t in trajs:
            for mode in ("thinking", "non_thinking"):
                rec = dict(t)
                rec["mode"] = mode
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Build capability-filtered RW-OPD prefixes across all 3 hybrid modes
    prefixes = []
    for seed_offset in range(3):
        cfg = DataPipelineConfig(seed=42 + seed_offset)
        prefixes.extend(build_rw_opd_dataset(trajs, cfg))

    pref_path = out_dir / "rw_opd_prefixes.jsonl"
    save_prefixes_jsonl(prefixes, pref_path)
    print(f"Wrote {len(trajs) * 2} SFT examples to {sft_path}")
    print(f"Wrote {len(prefixes)} capability-filtered RW-OPD prefixes to {pref_path}")


if __name__ == "__main__":
    main()
