"""Comprehensive pytest suite for Track B (formatting, data pipeline, judges, SFT, RW-OPD, audit)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from track_b.audit import LeakAuditGuard, has_consecutive_token_overlap, validate_cross_harness_response
from track_b.config import AuditConfig, DataPipelineConfig, RWOPDConfig
from track_b.data_pipeline import (
    build_rw_opd_dataset,
    detect_inter_turn_loop,
    detect_intra_turn_loop,
    load_prefixes_jsonl,
    save_prefixes_jsonl,
)
from track_b.formatting import (
    format_parallel_tool_calls,
    parse_parallel_tool_calls,
    render_prefix,
    render_sft_example,
)
from track_b.judges import HybridHeuristicJudge, compute_rw_opd_weights
from track_b.rw_opd import (
    InMemoryModelTeacherProvider,
    SequentialRWOPDTrainer,
    SimpleByteTokenizer,
    TinyCausalLM,
    compute_rw_opd_loss,
    extract_response_logprobs,
    verify_tokenizer_match,
)
from track_b.sft import MaskedSFTDataset, collate_sft_batch, compute_masked_sft_loss


def test_hybrid_thinking_modes_and_parallel_tools():
    history = [
        {"role": "user", "content": "Check two files."},
        {
            "role": "assistant",
            "thinking": "secret prior chain of thought",
            "content": "Calling tools.",
            "tool_calls": [
                {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
                {"id": "2", "name": "read_file", "arguments": {"path": "b.py"}},
            ],
        },
        {"role": "tool", "name": "read_file", "tool_call_id": "1", "content": "ok"},
    ]

    p_think = render_prefix(history, mode="thinking")
    p_non = render_prefix(history, mode="non_thinking")
    p_cross = render_prefix(history, mode="cross_mode")

    # thinking keeps history thoughts AND opens <think>\n
    assert "secret prior chain of thought" in p_think
    assert p_think.endswith("<|im_start|>assistant\n<think>\n")

    # non_thinking strips history thoughts AND prefills empty <think></think>
    assert "secret prior chain of thought" not in p_non
    assert p_non.endswith("<|im_start|>assistant\n<think></think>\n")

    # cross_mode strips history thoughts BUT opens <think>\n for current turn!
    assert "secret prior chain of thought" not in p_cross
    assert p_cross.endswith("<|im_start|>assistant\n<think>\n")

    # Parallel tool call roundtrip
    block = format_parallel_tool_calls(
        [
            {"name": "search", "arguments": {"q": "mHC"}},
            {"name": "read_file", "arguments": {"path": "README.md"}},
        ]
    )
    parsed = parse_parallel_tool_calls(block)
    assert parsed is not None and len(parsed) == 2
    assert [c["name"] for c in parsed] == ["search", "read_file"]


def test_capability_aware_filtering_and_inter_turn_loop_preservation():
    trajs = [
        {
            "id": "t1",
            "messages": [
                {"role": "user", "content": "Fix bug"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "bash", "arguments": {"cmd": "pytest"}}],
                    "teacher_score": 0.4,
                    "student_score": 0.4,  # filtered out
                },
                {"role": "tool", "name": "bash", "content": "Error: syntax error"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "bash", "arguments": {"cmd": "pytest"}}],
                    "teacher_score": 0.1,
                    "student_score": 0.1,  # filtered out
                },
                {"role": "tool", "name": "bash", "content": "Error: syntax error"},
                {
                    "role": "assistant",
                    "thinking": "Break the loop and inspect the file.",
                    "content": "Checking file and running linter in parallel.",
                    "tool_calls": [
                        {"name": "read_file", "arguments": {"path": "app.py"}},
                        {"name": "run_lint", "arguments": {"path": "app.py"}},
                    ],
                    "teacher_score": 0.95,
                    "student_score": 0.1,  # kept!
                },
            ],
        }
    ]

    assert detect_inter_turn_loop(trajs[0]["messages"][:5]) is True
    assert detect_intra_turn_loop(("repeat this exact phrase now please ok yes " * 4)) is True

    cfg = DataPipelineConfig(teacher_min_score=0.8, student_max_score=0.2, seed=7)
    prefixes = build_rw_opd_dataset(trajs, cfg)
    assert len(prefixes) == 1
    rec = prefixes[0]
    assert "inter_turn_loop" in rec.tags
    assert "tool_error_recovery" in rec.tags
    assert "parallel_tool_call" in rec.tags
    # Loop MUST remain inside prefix x_i so student learns to escape it
    assert rec.prompt_text.count('"cmd":"pytest"') == 2


def test_judge_and_reverse_minmax_weights():
    r_vals, w_vals = compute_rw_opd_weights([0.2, 0.6, 1.0])
    assert r_vals[0] == pytest.approx(0.0, abs=1e-4)
    assert r_vals[2] == pytest.approx(1.0, abs=1e-4)
    # Worst answer gets max weight (1.0), best gets min weight (0.0)
    assert w_vals[0] == pytest.approx(1.0, abs=1e-4)
    assert w_vals[2] == pytest.approx(0.0, abs=1e-4)

    # Identical failing batch still gets strong weight (not zero!)
    _, w_fail = compute_rw_opd_weights([0.1, 0.1, 0.1])
    assert all(w == pytest.approx(0.9, abs=1e-4) for w in w_fail)

    judge = HybridHeuristicJudge()
    teacher_tc = "<think>\nplan\n</think>\n" + format_parallel_tool_calls(
        [{"name": "read_file", "arguments": {"path": "a.py"}}, {"name": "grep", "arguments": {"q": "foo"}}]
    )
    good_student = teacher_tc
    bad_student = "I am not sure what to do."
    assert judge.score("", good_student, teacher_tc) > 0.95
    assert judge.score("", bad_student, teacher_tc) < 0.2


def test_tokenizer_match_guard():
    t1 = SimpleByteTokenizer()
    t2 = SimpleByteTokenizer()
    verify_tokenizer_match(t1, t2)

    t_bad = SimpleByteTokenizer()
    t_bad._vocab["<extra_token>"] = 999
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        verify_tokenizer_match(t1, t_bad)


def test_masked_sft_loss_ignores_prompt_tokens():
    tok = SimpleByteTokenizer()
    rec = {
        "mode": "thinking",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "thinking": "easy", "content": "World"},
        ],
    }
    prompt, comp = render_sft_example(rec["messages"], mode="thinking")
    assert prompt.endswith("<think>\n")
    assert "</think>\nWorld<|im_end|>" in comp

    ds = MaskedSFTDataset([rec], tok, max_seq_len=256)
    batch = collate_sft_batch([ds[0]])
    # Prompt positions strictly masked with -100
    assert (batch["labels"][0, : len(tok.encode(prompt))] == -100).all()

    model = TinyCausalLM()
    logits = model(batch["input_ids"])
    loss = compute_masked_sft_loss(logits, batch["labels"])
    assert torch.isfinite(loss) and float(loss.item()) > 0.0


def test_rw_opd_loss_math_and_clipping():
    # Student logprobs requiring grad; exact check of clipping [-10, 10], weights, and grad direction
    student_lp = torch.tensor([[-2.0, -3.0, -4.0], [-1.0, -2.0, -3.0]], requires_grad=True)
    old_lp = student_lp.detach().clone()
    # Sample 0 has huge positive advantage (+50 -> clipped to +10), sample 1 has negative (-20 -> clipped to -10)
    teacher_lp = torch.tensor([[48.0, 47.0, 46.0], [-21.0, -22.0, -23.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    weights = torch.tensor([1.0, 0.5])

    loss, stats = compute_rw_opd_loss(student_lp, old_lp, teacher_lp, mask, weights, advantage_clip=10.0)
    assert stats["clip_frac"] == pytest.approx(1.0)
    # Sample 0: w=1.0, mean(rho*A)=+10 -> -10; Sample 1: w=0.5, mean(rho*A)=-10 -> +5; batch mean = -2.5
    assert float(loss.item()) == pytest.approx(-2.5, abs=1e-5)

    loss.backward()
    # Positive advantage (sample 0) -> negative grad (gradient descent INCREASES student log-prob)
    assert float(student_lp.grad[0, 0].item()) < 0.0
    # Masked position (0, 2) must have exact zero grad
    assert float(student_lp.grad[0, 2].item()) == 0.0
    # Negative advantage (sample 1) -> positive grad (gradient descent DECREASES student log-prob)
    assert float(student_lp.grad[1, 0].item()) > 0.0


def test_sequential_4stage_rw_opd_end_to_end(tmp_path: Path):
    """Verify full 4-stage sequential RW-OPD with VRAM offload on CUDA (if available) or CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = SimpleByteTokenizer()
    student = TinyCausalLM(d_model=32, n_heads=2, n_layers=1).to(device)
    teacher = TinyCausalLM(d_model=32, n_heads=2, n_layers=1)

    trajs = [
        {
            "id": "demo_1",
            "messages": [
                {"role": "user", "content": "Sum 2+2"},
                {
                    "role": "assistant",
                    "thinking": "2+2=4",
                    "content": "\\boxed{4}",
                    "teacher_score": 0.95,
                    "student_score": 0.05,
                },
            ],
        },
        {
            "id": "demo_2",
            "messages": [
                {"role": "user", "content": "Sum 3+5"},
                {
                    "role": "assistant",
                    "thinking": "3+5=8",
                    "content": "\\boxed{8}",
                    "teacher_score": 0.90,
                    "student_score": 0.10,
                },
            ],
        },
    ]
    prefixes = build_rw_opd_dataset(trajs, DataPipelineConfig(seed=1))
    pref_path = tmp_path / "prefixes.jsonl"
    save_prefixes_jsonl(prefixes, pref_path)
    reloaded = load_prefixes_jsonl(pref_path)
    assert len(reloaded) == 2

    cfg = RWOPDConfig(
        run_name="test_rw_opd",
        output_dir=str(tmp_path / "runs"),
        sequential_offload=True,
        steps=3,
        batch_size=2,
        micro_batch_size=1,
        max_prompt_len=128,
        max_new_tokens=12,
        learning_rate=1e-3,
        log_every=1,
        save_every=0,
    )
    teacher_provider = InMemoryModelTeacherProvider(teacher, device=device, sequential_offload=True)
    trainer = SequentialRWOPDTrainer(student, tok, teacher_provider, HybridHeuristicJudge(), cfg, device=device)

    w_before = student.head.weight.detach().clone().cpu()
    history = trainer.train(reloaded)
    w_after = student.head.weight.detach().clone().cpu()

    assert len(history) == 3
    assert all(torch.isfinite(torch.tensor(h["rw_opd_loss"])) for h in history)
    # Weights must have updated cleanly after 3 RW-OPD steps
    assert float(torch.norm(w_after - w_before).item()) > 0.0
    assert (tmp_path / "runs" / "test_rw_opd" / "rw_opd_metrics.jsonl").exists()


def test_phase6_leak_audit_6_filters_and_cross_harness(tmp_path: Path):
    audit_log = tmp_path / "external_audit.jsonl"
    guard = LeakAuditGuard(AuditConfig(external_audit_log=str(audit_log), ngram_overlap_len=10))
    question = "Find the smallest prime number p such that p squared plus twelve is divisible by seven"

    # 1) HF domain banned
    res_hf = guard.check_retrieved_page("https://huggingface.co/datasets/foo", "harmless text", question, "q1")
    assert not res_hf.allowed and "filter_1_hf_domain_ban" in res_hf.triggered_filters

    # 2) 10-consecutive-token question overlap banned
    leaked_page = "Here is the exact problem: Find the smallest prime number p such that p squared plus twelve is..."
    assert has_consecutive_token_overlap(question, leaked_page, n=10)
    res_ov = guard.check_retrieved_page("https://mathblog.example.com/post", leaked_page, question, "q2")
    assert not res_ov.allowed and "filter_5_10gram_question_overlap" in res_ov.triggered_filters

    # 3) Clean documentation page allowed
    res_ok = guard.check_retrieved_page(
        "https://docs.python.org/3/library/math.html", "The math module provides mathematical functions.", question, "q3"
    )
    assert res_ok.allowed and res_ok.triggered_filters == []

    # External audit log must contain all 3 events outside agent context
    lines = [json.loads(x) for x in audit_log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3

    # Cross-harness dual-mode validation
    resp_think = "<think>\nChecking two files.\n</think>\n" + format_parallel_tool_calls(
        [{"name": "read_file", "arguments": {"path": "a.py"}}, {"name": "read_file", "arguments": {"path": "b.py"}}]
    )
    v = validate_cross_harness_response(resp_think, expect_thinking=True, expect_tool_calls=True)
    assert v["passed"] and v["parallel_tool_count"] == 2

    resp_fast = "<think></think>\nDone: 42."
    v_fast = validate_cross_harness_response(resp_fast, expect_thinking=False, expect_tool_calls=False)
    assert v_fast["passed"]
