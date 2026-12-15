"""RW-OPD data preparation: offline prefix slicing, targeted turn enhancement,
hybrid-thinking mixing, capability-aware sampling, and cached teacher responses.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import DataPipelineConfig
from .formatting import extract_thinking, parse_parallel_tool_calls, render_prefix, strip_thinking

_ERROR_PATTERNS = re.compile(
    r"(traceback|error:|exception|failed|permission denied|invalid arguments|syntaxerror|exit code [1-9])",
    flags=re.IGNORECASE,
)


@dataclass
class RWOPDPrefixRecord:
    prefix_id: str
    trajectory_id: str
    turn_index: int
    mode: str  # "thinking", "non_thinking", or "cross_mode"
    prompt_text: str
    teacher_response: str
    teacher_score: float
    student_score: float
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_intra_turn_loop(text: str, min_chunk_words: int = 8, repeats: int = 3) -> bool:
    """Detect degenerate repetition loops inside a single assistant turn."""
    words = text.split()
    if len(words) < min_chunk_words * repeats:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - min_chunk_words + 1):
        gram = tuple(words[i : i + min_chunk_words])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= repeats:
            return True
    return False


def detect_inter_turn_loop(history_before_turn: list[dict[str, Any]]) -> bool:
    """Detect repeated identical tool calls across consecutive assistant turns.

    Per RW-OPD Targeted Turn Enhancement: we KEEP the loop inside prefix x_i so the
    student learns to recognize and break out of inter-turn loops!
    """
    call_sigs: list[str] = []
    for msg in history_before_turn:
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or parse_parallel_tool_calls(msg.get("content", "") or "")
        if calls:
            sig = json.dumps(
                [(c.get("name"), c.get("arguments", {})) for c in calls],
                sort_keys=True,
                ensure_ascii=False,
            )
            call_sigs.append(sig)
    return len(call_sigs) >= 2 and call_sigs[-1] == call_sigs[-2]


def tag_assistant_turn(
    messages: list[dict[str, Any]],
    turn_idx: int,
) -> list[str]:
    """Identify targeted agentic turn types for RW-OPD turn enhancement."""
    tags: list[str] = []
    history = messages[:turn_idx]
    turn = messages[turn_idx]
    content = turn.get("content", "") or ""
    calls = turn.get("tool_calls") or parse_parallel_tool_calls(content)

    # 1. Parallel tool call (DeepSeek V4.1 1214 focus)
    if calls and len(calls) >= 2:
        tags.append("parallel_tool_call")
    elif calls:
        tags.append("tool_call")

    # 2. Tool error recovery: previous message was a tool turn containing an error
    if history and history[-1].get("role") == "tool":
        prev_tool_text = history[-1].get("content", "") or ""
        if _ERROR_PATTERNS.search(prev_tool_text):
            tags.append("tool_error_recovery")

    # 3. Broken tool call turn: next message is a tool turn reporting an error
    if turn_idx + 1 < len(messages) and messages[turn_idx + 1].get("role") == "tool":
        next_tool_text = messages[turn_idx + 1].get("content", "") or ""
        if _ERROR_PATTERNS.search(next_tool_text):
            tags.append("tool_error_turn")

    # 4. Intra-turn looping (present in student's own rollout or bad turn)
    if detect_intra_turn_loop(content):
        tags.append("intra_turn_loop")

    # 5. Inter-turn loop present in prefix history (student must learn to break out!)
    if detect_inter_turn_loop(history):
        tags.append("inter_turn_loop")

    # 6. Planning (first assistant turn) / final answer (last assistant turn) / long output
    prev_assistant_count = sum(1 for m in history if m.get("role") == "assistant")
    if prev_assistant_count == 0:
        tags.append("planning")
    if turn_idx == len(messages) - 1:
        tags.append("final_answer")
    if len(strip_thinking(content)) >= 1200:
        tags.append("long_output")

    return tags


def slice_trajectory_to_prefixes(
    trajectory: dict[str, Any],
    cfg: DataPipelineConfig,
    rng: random.Random,
) -> list[RWOPDPrefixRecord]:
    """Slice one multi-turn trajectory right before each scored assistant turn into RW-OPD prefixes.

    Applies:
    - Offline prefix slicing (no live tool execution needed during OPD)
    - Hybrid-thinking mode mixing (`thinking`, `non_thinking`, `cross_mode`)
    - Targeted turn tagging (tool error & recovery, inter/intra-turn loops, parallel tool calls)
    - Capability-aware filtering: keeps ONLY prefixes where teacher >= 0.8 AND student <= 0.2
    """
    traj_id = str(trajectory.get("id", "traj_0"))
    messages = trajectory["messages"]
    records: list[RWOPDPrefixRecord] = []

    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue

        # Each assistant turn can carry pre-evaluated teacher/student scores and cached teacher answer
        teacher_score = float(msg.get("teacher_score", trajectory.get("teacher_score", 1.0)))
        student_score = float(msg.get("student_score", trajectory.get("student_score", 0.0)))

        # Capability-aware sampling filter (RW-OPD core rule)
        if teacher_score < cfg.teacher_min_score or student_score > cfg.student_max_score:
            continue

        tags = tag_assistant_turn(messages, idx)
        if not cfg.include_parallel_tool_calls and "parallel_tool_call" in tags:
            continue

        # Choose hybrid-thinking mode (preserving inter-turn loop intact in history!)
        mode = rng.choices(cfg.hybrid_modes, weights=cfg.mode_weights, k=1)[0]
        history = messages[:idx]
        prompt_text = render_prefix(history, mode=mode)

        cached_teacher = msg.get("teacher_response")
        if cached_teacher is None:
            # Fall back to formatting the trajectory's gold assistant turn as cached teacher reference
            raw_content = msg.get("content", "") or ""
            thinking = msg.get("thinking", "") or ""
            tool_calls = msg.get("tool_calls")
            if "<think>" in raw_content:
                t_ext, vis = extract_thinking(raw_content)
                thinking = thinking or t_ext
                raw_content = vis
            if mode == "non_thinking":
                cached_teacher = raw_content.strip()
            else:
                cached_teacher = f"{thinking.strip()}\n</think>\n{raw_content.strip()}" if thinking else raw_content.strip()
            if tool_calls and "<tool_calls>" not in cached_teacher:
                from .formatting import format_parallel_tool_calls

                cached_teacher = f"{cached_teacher}\n{format_parallel_tool_calls(tool_calls)}".strip()

        records.append(
            RWOPDPrefixRecord(
                prefix_id=f"{traj_id}__turn_{idx}__{mode}",
                trajectory_id=traj_id,
                turn_index=idx,
                mode=mode,
                prompt_text=prompt_text,
                teacher_response=cached_teacher,
                teacher_score=teacher_score,
                student_score=student_score,
                tags=tags,
                metadata={"source": trajectory.get("source", "unknown")},
            )
        )

    return records


def build_rw_opd_dataset(
    trajectories: list[dict[str, Any]],
    cfg: DataPipelineConfig,
) -> list[RWOPDPrefixRecord]:
    """Slice and capability-filter a full list of trajectories into RW-OPD prefixes."""
    rng = random.Random(cfg.seed)
    all_records: list[RWOPDPrefixRecord] = []
    for traj in trajectories:
        all_records.extend(slice_trajectory_to_prefixes(traj, cfg, rng))
    return all_records


def save_prefixes_jsonl(records: list[RWOPDPrefixRecord], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


def load_prefixes_jsonl(path: str | Path) -> list[RWOPDPrefixRecord]:
    records: list[RWOPDPrefixRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(RWOPDPrefixRecord(**json.loads(line)))
    return records
