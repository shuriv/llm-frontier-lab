"""Phase 6 Honest Audit: 6 anti-leakage filters, external audit logging, and cross-harness checks."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import AuditConfig
from .formatting import extract_thinking, parse_parallel_tool_calls

_MIRROR_PATH_PATTERNS = re.compile(
    r"(datasets?/|benchmark|eval_data|test_split|swe-bench|osworld|terminal-bench|mmlu|gsm8k|math500)",
    flags=re.IGNORECASE,
)


def _tokenize_alnum(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def has_consecutive_token_overlap(question: str, page_text: str, n: int = 10) -> bool:
    """Return True if page_text contains >= n consecutive normalized tokens from question."""
    q_toks = _tokenize_alnum(question)
    p_toks = _tokenize_alnum(page_text)
    if len(q_toks) < n or len(p_toks) < n:
        return False
    q_ngrams = {tuple(q_toks[i : i + n]) for i in range(len(q_toks) - n + 1)}
    for j in range(len(p_toks) - n + 1):
        if tuple(p_toks[j : j + n]) in q_ngrams:
            return True
    return False


@dataclass
class LeakCheckResult:
    allowed: bool
    triggered_filters: list[str]


class LeakAuditGuard:
    """Implements the 6 anti-leakage filters from plan.md Phase 6 with external out-of-context logging."""

    def __init__(self, cfg: AuditConfig | None = None):
        self.cfg = cfg or AuditConfig()
        self.log_path = Path(self.cfg.external_audit_log)

    def check_retrieved_page(
        self,
        url: str,
        page_text: str,
        benchmark_question: str,
        task_id: str = "eval_task",
    ) -> LeakCheckResult:
        """Apply all 6 leak checks and write audit record strictly OUTSIDE the agent's context."""
        triggered: list[str] = []
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        path_q = f"{parsed.path}?{parsed.query}".lower()

        # Filter 1: Hugging Face host ban
        if any(host == d or host.endswith(f".{d}") for d in ("huggingface.co", "hf.co")):
            triggered.append("filter_1_hf_domain_ban")

        # Filter 2: General banned dataset-hosting domains
        if any(host == d or host.endswith(f".{d}") for d in self.cfg.banned_domains):
            if "filter_1_hf_domain_ban" not in triggered:
                triggered.append("filter_2_banned_dataset_domain")

        # Filter 3: Dataset / benchmark mirror URL path heuristic
        if _MIRROR_PATH_PATTERNS.search(path_q):
            triggered.append("filter_3_benchmark_mirror_url")

        # Filter 4: Raw JSONL/Parquet dataset dump URLs
        if any(parsed.path.lower().endswith(ext) for ext in (".jsonl", ".parquet", ".arrow", ".tsv")):
            triggered.append("filter_4_raw_dataset_file")

        # Filter 5: Exact 10-consecutive-token overlap with the benchmark question
        if has_consecutive_token_overlap(benchmark_question, page_text, n=self.cfg.ngram_overlap_len):
            triggered.append(f"filter_5_{self.cfg.ngram_overlap_len}gram_question_overlap")

        # Filter 6: Explicit ground-truth / answer-key leak markers paired with question keywords
        if re.search(r"(ground_truth|gold_answer|expected_output|answer_key)", page_text, flags=re.IGNORECASE):
            if has_consecutive_token_overlap(benchmark_question, page_text, n=max(5, self.cfg.ngram_overlap_len // 2)):
                triggered.append("filter_6_answer_key_marker")

        result = LeakCheckResult(allowed=(len(triggered) == 0), triggered_filters=triggered)
        self._write_external_log(task_id, url, result)
        return result

    def _write_external_log(self, task_id: str, url: str, result: LeakCheckResult) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.time(),
            "task_id": task_id,
            "url": url,
            "allowed": result.allowed,
            "triggered_filters": result.triggered_filters,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_cross_harness_response(
    response_text: str,
    expect_thinking: bool,
    expect_tool_calls: bool = False,
) -> dict[str, Any]:
    """Validate dual-mode formatting & cross-harness JSON tool-call interoperability."""
    thinking, visible = extract_thinking(response_text)
    calls = parse_parallel_tool_calls(visible)

    thinking_ok = bool(thinking) if expect_thinking else (not bool(thinking))
    tool_ok = (calls is not None and len(calls) > 0) if expect_tool_calls else True
    parallel_calls = len(calls) if calls else 0

    return {
        "thinking_ok": thinking_ok,
        "tool_ok": tool_ok,
        "parallel_tool_count": parallel_calls,
        "visible_chars": len(visible),
        "passed": thinking_ok and tool_ok and len(visible) > 0,
    }
