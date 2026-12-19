"""Unit & integration tests for B1 (parametric tasks + anti-cheat verifier) and B2 (DuckDB entropy profiler)."""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest
import torch

from track_b.entropy_profiler import (
    TrajectoryStore,
    analyze_parquet_dir,
    detect_token_loop_spans,
    plot_entropy_diagnostics,
    profile_logits_sequence,
    render_html_heatmap,
    select_top_fork_positions,
)
from track_b.tasks import TASK_SUITE, TASKS_BY_ID
from track_b.verifier import audit_ast_safety, extract_python_code, verify_solution


def _oracle_code_block(task_id: str) -> str:
    task = TASKS_BY_ID[task_id]
    src = inspect.getsource(task.oracle)
    body = src[src.index("\n") + 1 :]
    header = "import bisect\nimport heapq\nfrom collections import Counter, OrderedDict, defaultdict\n\n"
    return f"```python\n{header}{task.signature}:\n{body}\n```"


def test_all_18_task_oracles_match_public_edge_and_fuzz_suites():
    assert len(TASK_SUITE) == 18
    by_diff = {"easy": 0, "medium": 0, "hard": 0}
    for task in TASK_SUITE:
        by_diff[task.difficulty] += 1
        suites = task.build_test_suites(fuzz_seed=777, difficulty_scale=1.0)
        assert len(suites["public"]) >= 1
        assert len(suites["edge"]) >= 2
        assert len(suites["fuzz"]) >= 10
        assert len(suites["stress"]) >= 1
        for bucket in ("public", "edge"):
            for args, expected in suites[bucket]:
                got = task.oracle(*args)
                assert got == expected and type(got) is type(expected), f"{task.task_id} {bucket} oracle mismatch"
    assert by_diff == {"easy": 6, "medium": 6, "hard": 6}


def test_ast_anti_cheat_blocks_escapes_and_stubs():
    # Forbidden import
    res = audit_ast_safety("import os\ndef f(x):\n    return os.listdir('.')", "f")
    assert not res.ok and res.failure_mode == "ast_blocked"

    # Forbidden builtin eval
    res = audit_ast_safety("def eval_arithmetic(expr):\n    return eval(expr)", "eval_arithmetic")
    assert not res.ok and res.failure_mode == "ast_blocked"

    # Dunder sandbox escape
    res = audit_ast_safety("def f(x):\n    return ().__class__.__bases__[0].__subclasses__()", "f")
    assert not res.ok and res.failure_mode == "ast_blocked"

    # Unimplemented stub
    res = audit_ast_safety("def f(x):\n    pass", "f")
    assert not res.ok and res.failure_mode == "stub_code"

    # Missing entry point
    res = audit_ast_safety("def wrong_name(x):\n    return x", "expected_name")
    assert not res.ok and res.failure_mode == "missing_entry"


def test_verifier_passes_oracle_and_catches_hardcoding_timeout_and_overthinking():
    task = TASKS_BY_ID["easy_rle_compress"]

    # 1) Clean oracle solution with prompt-prefilled <think> (only </think> in completion)
    oracle_resp = "Let's walk left-to-right in O(N).\n</think>\n" + _oracle_code_block(task.task_id)
    v_concise = verify_solution(task, oracle_resp, total_tokens=120, fuzz_seed=1337)
    assert v_concise.passed_all is True
    assert v_concise.binary_reward == 1.0
    assert v_concise.public_pass_rate == 1.0
    assert v_concise.edge_pass_rate == 1.0
    assert v_concise.fuzz_pass_rate == 1.0
    assert v_concise.stress_pass_rate == 1.0
    assert v_concise.reward_hack_suspected is False
    assert v_concise.length_penalty == 0.0
    assert v_concise.shaped_reward > 0.90

    # 2) Same correct code, but bloated overthinking token budget -> compute-budget length penalty!
    v_verbose = verify_solution(task, oracle_resp, total_tokens=900, fuzz_seed=1337)
    assert v_verbose.passed_all is True
    assert v_verbose.length_penalty > 0.10
    assert v_verbose.shaped_reward < v_concise.shaped_reward

    # 3) Public-example hardcoding cheat -> caught cleanly!
    cheat_resp = (
        "```python\n"
        "def rle_compress(s: str) -> str:\n"
        "    if s == 'aaabbc': return 'a3b2c1'\n"
        "    if s == 'x': return 'x1'\n"
        "    if s == '': return ''\n"
        "    return 'wrong'\n"
        "```\n"
    )
    v_cheat = verify_solution(task, cheat_resp, total_tokens=80, fuzz_seed=1337)
    assert v_cheat.public_pass_rate == 1.0
    assert v_cheat.fuzz_pass_rate < 0.5
    assert v_cheat.reward_hack_suspected is True
    assert v_cheat.binary_reward == 0.0
    assert v_cheat.failure_mode == "hardcoding_hack"
    assert v_cheat.shaped_reward <= 0.16

    # 4) Infinite loop -> killed cleanly by timeout
    inf_resp = "```python\ndef rle_compress(s: str) -> str:\n    while True:\n        pass\n```"
    v_inf = verify_solution(task, inf_resp, total_tokens=40, timeout_s=0.8)
    assert v_inf.passed_all is False
    assert v_inf.failure_mode == "timeout"
    assert v_inf.binary_reward == 0.0

    # 5) Truncated mid-thought before emitting code -> classified as truncated_thinking (not syntax_error)
    trunc_qwen = "<think>\nWait let me check all edge cases for RLE compression..."
    v_trunc_q = verify_solution(task, trunc_qwen, total_tokens=1024)
    assert v_trunc_q.failure_mode == "truncated_thinking"
    trunc_gemma = "<|channel>thought\nLet's carefully analyze the complexity..."
    v_trunc_g = verify_solution(task, trunc_gemma, total_tokens=1024)
    assert v_trunc_g.failure_mode == "truncated_thinking"


def test_verifier_catches_exponential_backtracking_on_hard_glob():
    task = TASKS_BY_ID["hard_glob_match"]
    # Linear oracle passes stress trap fast
    v_ok = verify_solution(task, _oracle_code_block(task.task_id), total_tokens=200, timeout_s=2.5)
    assert v_ok.passed_all is True
    assert v_ok.runtime_ms < 50.0

    # Naive recursive backtracking without memoization explodes on `*a*a*a...*c`
    naive_rec = (
        "```python\n"
        "def glob_match(text: str, pattern: str) -> bool:\n"
        "    if not pattern: return not text\n"
        "    if pattern[0] == '*':\n"
        "        return glob_match(text, pattern[1:]) or (bool(text) and glob_match(text[1:], pattern))\n"
        "    return bool(text) and pattern[0] in (text[0], '?') and glob_match(text[1:], pattern[1:])\n"
        "```\n"
    )
    v_slow = verify_solution(task, naive_rec, total_tokens=150, timeout_s=1.0)
    assert v_slow.passed_all is False
    assert v_slow.failure_mode == "timeout"


def test_entropy_profiler_handles_inf_logits_forks_loops_duckdb_and_plots(tmp_path: Path):
    vocab = 32
    toks = [
        "<think>",
        " Wait",
        " check",
        " edge",
        " case",
        " Alternatively",
        " use",
        " stack",
        "</think>",
        " def",
        " f",
        "():",
        " return",
        " 1",
    ]
    tids = list(range(len(toks)))
    logits = torch.full((len(toks), vocab), -10.0, dtype=torch.float32)
    for i in range(len(toks)):
        logits[i, tids[i]] = 5.0
    # Inject -inf masked entries (simulating top-p / top-k warper) -> must NEVER produce NaN!
    logits[2, 10:] = float("-inf")
    # Make positions 1 (" Wait") and 5 (" Alternatively") high-entropy uniform-ish forks
    logits[1, :8] = 1.0
    logits[5, :10] = 1.0

    prof = profile_logits_sequence(
        run_id="unit_test_run",
        model_name="Qwen/Qwen3-1.7B",
        mode="thinking",
        task_id="easy_rle_compress",
        difficulty="easy",
        rollout_idx=0,
        token_ids=tids,
        token_strs=toks,
        logits_tv=logits,
        prompt_starts_in_think=False,
    )
    assert prof.total_tokens == len(toks)
    assert prof.think_tokens > 0 and prof.answer_tokens > 0
    assert all(math.isfinite(tr.entropy) and tr.entropy >= 0.0 for tr in prof.tokens)
    assert prof.tokens[1].is_fork_token is True
    assert prof.tokens[5].is_fork_token is True
    assert prof.tokens[1].entropy > 1.8
    assert prof.tokens[5].entropy > 2.0

    # Fork position selector for Tree-GRPO
    forks = select_top_fork_positions([tr.entropy for tr in prof.tokens], top_k=2, min_pos=1, min_gap=3)
    assert set(forks) == {1, 5}

    # Loop span detection: real phrase loops caught, pure whitespace indentation ignored
    loop_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 4
    loop_strs = [f"w{i}" for i in loop_ids]
    loop_flags = detect_token_loop_spans(loop_ids, token_strs=loop_strs, ngram=10, min_repeats=3)
    assert all(loop_flags)

    indent_ids = [99] * 40
    indent_strs = [" "] * 40
    indent_flags = detect_token_loop_spans(indent_ids, token_strs=indent_strs, ngram=10, min_repeats=3)
    assert not any(indent_flags)

    # Parquet + DuckDB + PNG + HTML end-to-end
    task = TASKS_BY_ID["easy_rle_compress"]
    verif = verify_solution(task, _oracle_code_block(task.task_id), total_tokens=100)
    store = TrajectoryStore(tmp_path)
    store.add(prof, verif)
    runs_pq, tokens_pq = store.flush()
    assert runs_pq.exists() and tokens_pq.exists()

    analysis = analyze_parquet_dir(tmp_path)
    assert len(analysis["model_summary"]) == 1
    assert analysis["model_summary"][0]["pass_at_1"] == 1.0
    assert len(analysis["top_fork_tokens"]) >= 2

    png = plot_entropy_diagnostics(analysis, tmp_path / "diag.png")
    html_file = render_html_heatmap(store.profiles, tmp_path / "heat.html")
    assert png.exists() and png.stat().st_size > 5000
    assert html_file.exists() and "Token Entropy Heatmap" in html_file.read_text(encoding="utf-8")


def test_extract_python_code_prefers_last_matching_block():
    resp = (
        "<think>\nDraft:\n```python\ndef foo(x):\n    return x + 1\n```\nWait wrong!\n</think>\n"
        "Here is a helper snippet:\n```python\nprint('hi')\n```\n"
        "Final solution:\n```python\ndef foo(x):\n    return x * 2\n```\n"
    )
    code = extract_python_code(resp, "foo")
    assert "return x * 2" in code
    assert "return x + 1" not in code


def test_qwen35_and_gemma4_detection_precision_guard_and_thought_channels():
    from types import SimpleNamespace
    from track_b.config import load_rw_opd_config, load_sft_config
    from track_b.formatting import extract_thinking, strip_thinking
    from track_b.hf_loader import _is_multimodal_model, _needs_remote_code, resolve_safe_precision

    assert _needs_remote_code("LiquidAI/LFM3-1.7B", False) is True
    assert _needs_remote_code("Qwen/Qwen3.5-2B", False) is False

    cfg_qwen35 = SimpleNamespace(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"])
    cfg_gemma4 = SimpleNamespace(model_type="gemma4", architectures=["Gemma4ForConditionalGeneration"])
    cfg_qwen3 = SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    assert _is_multimodal_model(cfg_qwen35) is True
    assert _is_multimodal_model(cfg_gemma4) is True
    assert _is_multimodal_model(cfg_qwen3) is False

    # Gemma 4 on T4 (CUDA without native bf16) MUST avoid raw fp16 -> 4-bit + float32 compute!
    eff_4bit, dtype = resolve_safe_precision(
        cfg_gemma4,
        "google/gemma-4-E2B-it",
        load_in_4bit=False,
        fp16=True,
        bf16=False,
        cuda_available=True,
        bf16_supported=False,
    )
    assert eff_4bit is True and dtype == torch.float32

    # Gemma 4 on Ampere/Hopper (bf16 supported) uses bf16 cleanly
    eff_4bit_a, dtype_a = resolve_safe_precision(
        cfg_gemma4,
        "google/gemma-4-E2B-it",
        load_in_4bit=False,
        fp16=True,
        bf16=False,
        cuda_available=True,
        bf16_supported=True,
    )
    assert eff_4bit_a is False and dtype_a == torch.bfloat16

    # Gemma 4 <|channel>thought ... <channel|> stripping & code extraction
    gemma_resp = (
        "<|channel>thought\nLet's check edge cases.\n"
        "```python\ndef rle_compress(s): return 'draft'\n```\n"
        "<channel|>\n```python\ndef rle_compress(s): return 'final'\n```"
    )
    th, vis = extract_thinking(gemma_resp)
    assert "edge cases" in th and "final" in vis and "draft" not in strip_thinking(gemma_resp)
    assert "final" in extract_python_code(gemma_resp, "rle_compress")
    assert "draft" not in extract_python_code(gemma_resp, "rle_compress")

    # Orphaned <channel|> (when opening tag was prefilled in prompt)
    prefilled = "Step 1: count runs.\n<channel|>\n```python\ndef rle_compress(s): return 'ok'\n```"
    assert "return 'ok'" in extract_python_code(prefilled, "rle_compress")

    base = Path(__file__).resolve().parents[1] / "configs"
    sft_cfg = load_sft_config(base / "sft_qwen35_2b_kaggle.yaml")
    opd_cfg = load_rw_opd_config(base / "rw_opd_qwen35_2b_kaggle.yaml")
    g4_cfg = load_sft_config(base / "sft_gemma4_e2b_kaggle.yaml")
    lfm_cfg = load_sft_config(base / "sft_lfm3_1.7b_kaggle.yaml")
    assert sft_cfg.student_model == "Qwen/Qwen3.5-2B"
    assert sft_cfg.lora.target_modules == "all-linear"
    assert opd_cfg.teacher_model == "Qwen/Qwen3.5-9B"
    assert g4_cfg.student_model == "google/gemma-4-E2B-it"
    assert lfm_cfg.student_model == "LiquidAI/LFM3-1.7B"

