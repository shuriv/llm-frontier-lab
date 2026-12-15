"""Judges and RW-OPD batch min-max reverse weighting (w_i = 1 - r_i)."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter

from .data_pipeline import detect_intra_turn_loop
from .formatting import parse_parallel_tool_calls, strip_thinking


def compute_rw_opd_weights(judge_scores: list[float], eps: float = 1e-6) -> tuple[list[float], list[float]]:
    """Compute batch min-max normalized scores r_i and reverse weights w_i = 1 - r_i.

    Worst student rollouts receive w_i -> 1.0 (maximum distillation gradient);
    best rollouts receive w_i -> 0.0.
    If all scores in the batch are identical, fall back to w_i = 1 - clip(u_i, 0, 1)
    so a uniformly failing batch still receives strong gradient (and a uniformly
    perfect batch does not get noisy amplified updates).
    """
    if not judge_scores:
        return [], []
    u_min = min(judge_scores)
    u_max = max(judge_scores)
    span = u_max - u_min

    if span < eps:
        r_vals = [max(0.0, min(1.0, float(u))) for u in judge_scores]
    else:
        r_vals = [(float(u) - u_min) / (span + eps) for u in judge_scores]

    w_vals = [max(0.0, min(1.0, 1.0 - r)) for r in r_vals]
    return r_vals, w_vals


class BaseJudge(ABC):
    @abstractmethod
    def score(self, prompt: str, student_response: str, cached_teacher_response: str) -> float:
        """Return quality score u_i in [0.0, 1.0] comparing student_response to cached teacher."""


def _token_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"\w+", pred.lower())
    r_toks = re.findall(r"\w+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


class HybridHeuristicJudge(BaseJudge):
    """Zero-cost local judge comparing student rollouts against cached teacher references.

    Checks:
    1. Parallel tool-call structural validity + tool-name F1 when the teacher emits <tool_calls>.
    2. Visible-answer token F1 (after stripping <think>...</think>).
    3. Penalty for degenerate intra-turn repetition loops or malformed JSON tool calls.
    """

    def score(self, prompt: str, student_response: str, cached_teacher_response: str) -> float:
        del prompt  # Unused in reference-based heuristic scoring
        student_vis = strip_thinking(student_response)
        teacher_vis = strip_thinking(cached_teacher_response)

        if not student_vis.strip():
            return 0.0

        # Penalize degenerate repetition loops harshly
        loop_penalty = 0.5 if detect_intra_turn_loop(student_response) else 1.0

        teacher_calls = parse_parallel_tool_calls(teacher_vis)
        if teacher_calls is not None:
            student_calls = parse_parallel_tool_calls(student_vis)
            if student_calls is None:
                # Teacher needed structured tool calls, student failed JSON/schema format
                return round(0.1 * _token_f1(student_vis, teacher_vis) * loop_penalty, 4)

            t_names = Counter(c["name"] for c in teacher_calls)
            s_names = Counter(c["name"] for c in student_calls)
            overlap = sum((t_names & s_names).values())
            name_f1 = (2.0 * overlap) / (sum(t_names.values()) + sum(s_names.values()))
            arg_f1 = _token_f1(json.dumps(student_calls, sort_keys=True), json.dumps(teacher_calls, sort_keys=True))
            # Bonus if student matched parallel batching count
            parallel_bonus = 1.0 if len(student_calls) == len(teacher_calls) else 0.85
            raw = (0.5 * name_f1 + 0.5 * arg_f1) * parallel_bonus * loop_penalty
            return max(0.0, min(1.0, float(raw)))

        # Non-tool text/math response
        text_f1 = _token_f1(student_vis, teacher_vis)
        boxed_ref = re.findall(r"\\boxed\{([^}]+)\}", teacher_vis)
        if boxed_ref:
            boxed_pred = re.findall(r"\\boxed\{([^}]+)\}", student_vis)
            exact_math = 1.0 if (boxed_pred and boxed_pred[-1].strip() == boxed_ref[-1].strip()) else 0.0
            raw = (0.75 * exact_math + 0.25 * text_f1) * loop_penalty
        else:
            raw = text_f1 * loop_penalty
        return max(0.0, min(1.0, float(raw)))


class OpenAICompatibleLLMJudge(BaseJudge):
    """Calls any OpenAI-compatible chat endpoint to grade student vs cached teacher in [0, 1]."""

    def __init__(self, api_base: str, model: str, api_key_env: str = "JUDGE_API_KEY", timeout: int = 30):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout = timeout

    def score(self, prompt: str, student_response: str, cached_teacher_response: str) -> float:
        rubric = (
            "Grade the STUDENT response against the REFERENCE TEACHER response on a scale from 0.0 to 1.0.\n"
            "Check factual correctness, tool-call validity (including parallel tool batching), and freedom from loops.\n"
            'Respond ONLY with JSON: {"score": <float between 0.0 and 1.0>}.'
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": rubric},
                {
                    "role": "user",
                    "content": (
                        f"PROMPT:\n{prompt[-2000:]}\n\n"
                        f"REFERENCE TEACHER:\n{cached_teacher_response[:2000]}\n\n"
                        f"STUDENT:\n{student_response[:2000]}"
                    ),
                },
            ],
        }
        req = urllib.request.Request(
            url=f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        match = re.search(r"([01](?:\.\d+)?)", content)
        if not match:
            return 0.0
        return max(0.0, min(1.0, float(match.group(1))))
