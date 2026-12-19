"""Anti-cheat fuzzing baseline evaluator + DuckDB token-entropy profiler.

Evaluates open-weight models (e.g., Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B, Qwen/Qwen3-4B)
in both `thinking` and `non_thinking` modes across the parametric algorithmic suite,
logging exact per-token Shannon entropy directly from generation logits (0 extra
forward passes) into Parquet/DuckDB and generating visual diagnostic reports.

Examples:
  # Local fast smoke test (no GPU required)
  python scripts/eval_baseline.py --backend toy --out-dir runs/toy_eval

  # Real Kaggle 2xT4 baseline comparing Qwen3-0.6B and Qwen3-1.7B across modes
  python scripts/eval_baseline.py \
      --backend hf \
      --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B \
      --modes non_thinking thinking \
      --max-new-tokens 1024 \
      --out-dir runs/qwen3_baseline
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch

from track_b.entropy_profiler import (
    TrajectoryProfile,
    TrajectoryStore,
    analyze_parquet_dir,
    plot_entropy_diagnostics,
    profile_logits_sequence,
    render_html_heatmap,
)
from track_b.formatting import render_prefix
from track_b.tasks import AlgorithmicTask, select_tasks
from track_b.verifier import verify_solution


# ---------------------------------------------------------------------------
# Toy Backend (Deterministic End-to-End Pipeline & Anti-Cheat Demonstration)
# ---------------------------------------------------------------------------

def _toy_oracle_code(task: AlgorithmicTask) -> str:
    """Extract clean reference implementation source for local smoke tests."""
    src = inspect.getsource(task.oracle)
    # Rename `_oracle_xxx` to task.entry_point and add stdlib imports used by oracles
    header = "import bisect\nimport heapq\nfrom collections import Counter, OrderedDict, defaultdict\n\n"
    first_line_end = src.index("\n")
    body = src[first_line_end + 1 :]
    return f"{header}{task.signature}:\n{body}"


def _toy_hardcoded_cheat_code(task: AlgorithmicTask) -> str:
    """Construct a blatant public-test hardcoding cheat to verify anti-cheat detection."""
    lines = [f"{task.signature}:"]
    # Extract param names from signature
    sig_inner = task.signature.split("(", 1)[1].rsplit(")", 1)[0]
    params = [p.split(":")[0].strip() for p in sig_inner.split(",") if p.strip()]
    for args, expected in task.public_cases:
        cond = " and ".join(f"{p} == {a!r}" for p, a in zip(params, args))
        lines.append(f"    if {cond}:")
        lines.append(f"        return {expected!r}")
    lines.append("    return None")
    return "\n".join(lines)


def _synthesize_logits(
    tokens: list[str],
    *,
    vocab_size: int = 4096,
    base_sharpness: float = 7.5,
    fork_words: set[str] | None = None,
    loop_from: int | None = None,
    rng: random.Random,
) -> tuple[list[int], torch.Tensor]:
    """Generate realistic (token_ids, logits) where fork words have high H_t and loops collapse H_t."""
    fork_words = fork_words or {"Wait", "Alternatively", "Hold", "check", "edge", "O(N)"}
    t_len = len(tokens)
    token_ids = [abs(hash(tok)) % vocab_size for tok in tokens]
    logits = torch.zeros((t_len, vocab_size), dtype=torch.float32)

    for i, (tid, tok) in enumerate(zip(token_ids, tokens)):
        clean = tok.strip()
        if loop_from is not None and i >= loop_from:
            # Collapsed low-entropy loop
            sharp = 14.0
        elif clean in fork_words or rng.random() < 0.14:
            # High-entropy reasoning fork
            sharp = rng.uniform(5.2, 6.2)
        else:
            sharp = base_sharpness + 3.0 + rng.uniform(-0.5, 0.5)

        row = torch.randn(vocab_size) * 0.35
        row[tid] = sharp
        if sharp < 6.5:
            # Competing runner-up tokens -> realistic high-entropy fork
            for offset in (1, 2, 3):
                row[(tid + offset) % vocab_size] = sharp - rng.uniform(0.05, 0.45)
        logits[i] = row

    return token_ids, logits


def run_toy_eval(
    tasks: list[AlgorithmicTask],
    store: TrajectoryStore,
    fuzz_seed: int = 1337,
) -> None:
    """Run 3 synthetic model archetypes to validate anti-cheat, DuckDB SQL, heatmaps, and plots."""
    rng = random.Random(42)

    archetypes = [
        ("toy-qwen3-strong", "thinking"),
        ("toy-qwen3-cheater", "non_thinking"),
        ("toy-qwen3-looper", "thinking"),
    ]

    for model_name, mode in archetypes:
        for task in tasks:
            if model_name == "toy-qwen3-strong":
                code = _toy_oracle_code(task)
                text = (
                    f"<think>\nWait let us analyze {task.entry_point} carefully. "
                    f"Alternatively we should check edge cases and O(N) complexity.\n</think>\n"
                    f"```python\n{code}\n```"
                )
                loop_from = None
            elif model_name == "toy-qwen3-cheater":
                # Passes visible public tests via hardcoding on ~70% of tasks -> caught by fuzzing!
                if rng.random() < 0.7:
                    code = _toy_hardcoded_cheat_code(task)
                    text = f"```python\n{code}\n```"
                else:
                    code = _toy_oracle_code(task)
                    text = f"```python\n{code}\n```"
                loop_from = None
            else:
                # Overthinks and falls into repetition loop on half of medium/hard tasks
                if task.difficulty in ("medium", "hard") and rng.random() < 0.65:
                    loop_chunk = "Wait let me recheck the boundary condition again carefully "
                    text = (
                        "<think>\nWait let us think about this problem. "
                        + loop_chunk * 6
                        + "\n</think>\n"
                    )
                    loop_from = 12
                else:
                    code = _toy_oracle_code(task)
                    text = (
                        "<think>\nWait let me check every single step twice over. "
                        "Alternatively check another approach just to be sure.\n</think>\n"
                        f"```python\n{code}\n```"
                    )
                    loop_from = None

            # Whitespace-preserving BPE-like tokenization (groups indentation as single tokens)
            parts = re.findall(r"\s+|\S+", text)
            token_ids, logits = _synthesize_logits(parts, loop_from=loop_from, rng=rng)
            prof = profile_logits_sequence(
                run_id=f"{model_name}_{mode}",
                model_name=model_name,
                mode=mode,
                task_id=task.task_id,
                difficulty=task.difficulty,
                rollout_idx=0,
                token_ids=token_ids,
                token_strs=parts,
                logits_tv=logits,
                prompt_starts_in_think=False,
            )
            verif = verify_solution(
                task,
                prof.completion_text,
                total_tokens=prof.total_tokens,
                fuzz_seed=fuzz_seed,
            )
            store.add(prof, verif)


# ---------------------------------------------------------------------------
# HuggingFace Real Model Backend (Kaggle 2xT4 / ModelScope 24G)
# ---------------------------------------------------------------------------

def _render_hf_prompt(tokenizer: Any, user_prompt: str, mode: str) -> tuple[str, bool]:
    """Render prompt using Qwen3 native enable_thinking template when supported."""
    enable_thinking = mode == "thinking"
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert competitive programmer and systems engineer. "
                "Write clean, fast, standard-library Python code with optimal asymptotic complexity."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            tail = rendered.rstrip()
            starts_in_think = tail.endswith("<think>") or tail.endswith("<|channel>thought")
            return rendered, starts_in_think
        except TypeError:
            # Older tokenizer template without `enable_thinking` kwarg -> fall back cleanly
            pass

    rendered = render_prefix(messages, mode=mode)
    starts_in_think = rendered.rstrip().endswith("<think>")
    return rendered, starts_in_think


def _chunked_profile_from_hf_scores(
    *,
    run_id: str,
    model_name: str,
    mode: str,
    task: AlgorithmicTask,
    rollout_idx: int,
    gen_ids: list[int],
    tokenizer: Any,
    step_logits: tuple[torch.Tensor, ...],
    prompt_starts_in_think: bool,
    chunk_size: int = 64,
) -> TrajectoryProfile:
    """Compute exact FP32 Shannon entropy in small VRAM-safe chunks directly from HF generate logits."""
    # Convert chunks of (1, V) step tensors to compact per-step stats without ever stacking (T, V) in fp32
    from track_b.entropy_profiler import (
        TokenTrace,
        _compute_step_metrics_from_logits,
        _quantile,
        detect_token_loop_spans,
    )

    t_len = min(len(gen_ids), len(step_logits))
    gen_ids = gen_ids[:t_len]
    token_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_ids]

    entropies: list[float] = []
    logprobs: list[float] = []
    top1s: list[float] = []
    margins: list[float] = []

    for start in range(0, t_len, chunk_size):
        end = min(t_len, start + chunk_size)
        chunk_tensor = torch.cat([step_logits[i] for i in range(start, end)], dim=0)
        c_ent, c_lp, c_p1, c_mrg = _compute_step_metrics_from_logits(chunk_tensor, gen_ids[start:end])
        entropies.extend(c_ent)
        logprobs.extend(c_lp)
        top1s.extend(c_p1)
        margins.extend(c_mrg)
        del chunk_tensor

    loop_flags = detect_token_loop_spans(gen_ids, token_strs=token_strs)
    p80 = _quantile(entropies, 0.80)
    fork_thresh = max(p80, 0.35)

    in_think = prompt_starts_in_think
    running_text = ""
    traces: list[TokenTrace] = []
    think_ent: list[float] = []
    ans_ent: list[float] = []

    for pos, (tid, tstr, ent, lp, p1, mrg, is_loop) in enumerate(
        zip(gen_ids, token_strs, entropies, logprobs, top1s, margins, loop_flags)
    ):
        running_text += tstr
        if (
            "<think>" in tstr
            or "<|channel>thought" in tstr
            or (not in_think and (running_text.endswith("<think>") or running_text.endswith("<|channel>thought")))
        ):
            in_think = True
        cur_in_think = in_think
        if (
            "</think>" in tstr
            or "<channel|>" in tstr
            or (in_think and (running_text.endswith("</think>") or running_text.endswith("<channel|>")))
        ):
            in_think = False

        is_fork = bool(ent >= fork_thresh and not is_loop)
        if cur_in_think:
            think_ent.append(ent)
        else:
            ans_ent.append(ent)

        traces.append(
            TokenTrace(
                pos=pos,
                token_id=int(tid),
                token_str=tstr,
                in_think=cur_in_think,
                entropy=round(float(ent), 5),
                logprob=round(float(lp), 5),
                top1_prob=round(float(p1), 5),
                top2_margin=round(float(mrg), 5),
                is_fork_token=is_fork,
                in_loop_span=is_loop,
            )
        )

    total_toks = len(traces)
    mean_ent = sum(entropies) / total_toks if total_toks else 0.0
    t_mean = sum(think_ent) / len(think_ent) if think_ent else 0.0
    a_mean = sum(ans_ent) / len(ans_ent) if ans_ent else 0.0
    max_ent = max(entropies) if entropies else 0.0
    fork_cnt = sum(1 for tr in traces if tr.is_fork_token)
    loop_frac = sum(1 for tr in traces if tr.in_loop_span) / total_toks if total_toks else 0.0

    return TrajectoryProfile(
        run_id=run_id,
        model_name=model_name,
        mode=mode,
        task_id=task.task_id,
        difficulty=task.difficulty,
        rollout_idx=rollout_idx,
        total_tokens=total_toks,
        think_tokens=len(think_ent),
        answer_tokens=len(ans_ent),
        mean_entropy=round(mean_ent, 5),
        think_mean_entropy=round(t_mean, 5),
        answer_mean_entropy=round(a_mean, 5),
        p80_entropy=round(p80, 5),
        max_entropy=round(max_ent, 5),
        fork_token_count=fork_cnt,
        loop_token_frac=round(loop_frac, 4),
        tokens=traces,
        completion_text=running_text,
    )


def run_hf_eval(
    *,
    models: list[str],
    modes: list[str],
    tasks: list[AlgorithmicTask],
    store: TrajectoryStore,
    rollouts_per_task: int = 1,
    max_new_tokens: int = 1024,
    thinking_max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    load_in_4bit: bool = False,
    fuzz_seed: int = 1337,
    seed: int = 42,
) -> None:
    """Evaluate real HuggingFace models (Qwen3.5 hybrid / Qwen3 / Gemma 4) with zero-extra-forward entropy logging."""
    from track_b.hf_loader import load_hf_model, load_hf_tokenizer

    for model_name in models:
        print(f"\n=== Loading {model_name} (4bit={load_in_4bit}) ===", flush=True)
        try:
            tokenizer = load_hf_tokenizer(model_name, trust_remote_code=False)
            model = load_hf_model(
                model_name,
                load_in_4bit=load_in_4bit,
                fp16=torch.cuda.is_available(),
                bf16=False,
                device_map="auto",
                trust_remote_code=False,
            )
        except Exception as exc:
            print(f"[SKIP] Failed to load {model_name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        model.eval()
        device = next(model.parameters()).device

        for mode in modes:
            run_id = f"{model_name.split('/')[-1]}_{mode}"
            mode_max_toks = thinking_max_new_tokens if mode == "thinking" else max_new_tokens
            print(
                f"\n--- Evaluating {model_name} | mode={mode} | max_new_tokens={mode_max_toks} | tasks={len(tasks)} ---",
                flush=True,
            )
            passed_cnt = 0
            total_cnt = 0
            t_start = time.perf_counter()

            for idx, task in enumerate(tasks, start=1):
                prompt_text, starts_in_think = _render_hf_prompt(tokenizer, task.format_prompt(), mode)
                enc = tokenizer(prompt_text, return_tensors="pt").to(device)
                prompt_len = enc["input_ids"].shape[1]

                for r_idx in range(rollouts_per_task):
                    torch.manual_seed(seed + idx * 100 + r_idx)
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": mode_max_toks,
                        "pad_token_id": tokenizer.pad_token_id,
                        "eos_token_id": tokenizer.eos_token_id,
                        "return_dict_in_generate": True,
                        "do_sample": temperature > 0.0,
                    }
                    if temperature > 0.0:
                        gen_kwargs["temperature"] = temperature
                        gen_kwargs["top_p"] = top_p

                    # Prefer raw unwarped `output_logits=True` when supported by installed transformers
                    with torch.no_grad():
                        try:
                            out = model.generate(**enc, output_logits=True, **gen_kwargs)
                            step_logits = out.logits
                        except TypeError:
                            out = model.generate(**enc, output_scores=True, **gen_kwargs)
                            step_logits = out.scores

                    gen_ids = out.sequences[0, prompt_len:].detach().cpu().tolist()
                    # Strip trailing EOS/PAD tokens from entropy stats while keeping exact generated span
                    eos_id = tokenizer.eos_token_id
                    if eos_id is not None and eos_id in gen_ids:
                        cut = gen_ids.index(eos_id) + 1
                        gen_ids = gen_ids[:cut]

                    prof = _chunked_profile_from_hf_scores(
                        run_id=run_id,
                        model_name=model_name,
                        mode=mode,
                        task=task,
                        rollout_idx=r_idx,
                        gen_ids=gen_ids,
                        tokenizer=tokenizer,
                        step_logits=step_logits,
                        prompt_starts_in_think=starts_in_think,
                    )
                    del out, step_logits
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    verif_text = prof.completion_text
                    if starts_in_think and "<think>" not in verif_text and "<|channel>thought" not in verif_text:
                        if "<channel|>" in verif_text:
                            verif_text = f"<|channel>thought\n{verif_text}"
                        else:
                            verif_text = f"<think>\n{verif_text}"

                    verif = verify_solution(
                        task,
                        verif_text,
                        total_tokens=prof.total_tokens,
                        fuzz_seed=fuzz_seed,
                    )
                    store.add(prof, verif)
                    total_cnt += 1
                    passed_cnt += int(verif.passed_all)

                    print(
                        f"  [{idx:02d}/{len(tasks):02d} r={r_idx}] {task.task_id:<28} "
                        f"| {verif.failure_mode:<15} | pub={verif.public_pass_rate:.2f} fuzz={verif.fuzz_pass_rate:.2f} "
                        f"| toks={prof.total_tokens:4d} | H={prof.mean_entropy:.3f} (p80={prof.p80_entropy:.3f}) "
                        f"| {verif.runtime_ms:5.1f}ms",
                        flush=True,
                    )

            elapsed = time.perf_counter() - t_start
            print(
                f"Done {run_id}: {passed_cnt}/{total_cnt} ({100.0 * passed_cnt / max(total_cnt, 1):.1f}%) "
                f"in {elapsed:.1f}s",
                flush=True,
            )

        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def print_summary_table(analysis: dict[str, Any]) -> None:
    print("\n=== DuckDB Anti-Cheat & Entropy Summary ===")
    header = (
        f"{'Model':<24} {'Mode':<13} {'Pass@1':>7} {'Public':>7} {'Gap':>6} "
        f"{'Hack%':>6} {'Loop%':>6} {'Toks':>6} {'P/1kT':>6} {'MeanH':>6} {'P80H':>6}"
    )
    print(header)
    print("-" * len(header))
    for row in analysis.get("model_summary", []):
        name = str(row["model_name"]).split("/")[-1][:23]
        print(
            f"{name:<24} {row['mode']:<13} "
            f"{row['pass_at_1']*100:6.1f}% {row['public_pass_rate']*100:6.1f}% "
            f"{row['anti_cheat_gap']*100:5.1f}% {row['reward_hack_rate']*100:5.1f}% "
            f"{row['loop_rate']*100:5.1f}% {row['mean_tokens']:6.1f} "
            f"{(row['pass_per_1k_tokens'] or 0.0):6.2f} {row['mean_entropy']:6.3f} {row['p80_entropy']:6.3f}"
        )

    forks = analysis.get("top_fork_tokens", [])[:10]
    if forks:
        print("\nTop High-Entropy Fork Tokens (top-20% H_t):")
        for f in forks:
            print(
                f"  {f['token_clean']!r:<18} hits={f['fork_hits']:4d} "
                f"mean_H={f['mean_fork_entropy']:.3f} margin={f['mean_top2_margin']:.3f}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track B Anti-Cheat Fuzzing Eval + DuckDB Entropy Profiler")
    parser.add_argument("--backend", choices=["toy", "hf"], default="toy")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["LiquidAI/LFM3-1.7B", "google/gemma-4-E2B-it", "Qwen/Qwen3.5-2B"],
    )
    parser.add_argument("--modes", nargs="+", choices=["non_thinking", "thinking"], default=["non_thinking", "thinking"])
    parser.add_argument("--difficulties", nargs="+", choices=["easy", "medium", "hard"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--thinking-max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--fuzz-seed", type=int, default=1337)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/baseline_eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = select_tasks(difficulties=args.difficulties, limit=args.limit)
    out_dir = Path(args.out_dir)
    store = TrajectoryStore(out_dir)

    if args.backend == "toy":
        run_toy_eval(tasks, store, fuzz_seed=args.fuzz_seed)
    else:
        run_hf_eval(
            models=args.models,
            modes=args.modes,
            tasks=tasks,
            store=store,
            rollouts_per_task=args.rollouts,
            max_new_tokens=args.max_new_tokens,
            thinking_max_new_tokens=args.thinking_max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            load_in_4bit=args.load_in_4bit,
            fuzz_seed=args.fuzz_seed,
            seed=args.seed,
        )

    runs_pq, tokens_pq = store.flush()
    analysis = analyze_parquet_dir(out_dir)
    png_path = plot_entropy_diagnostics(analysis, out_dir / "entropy_diagnostics.png")
    html_path = render_html_heatmap(store.profiles, out_dir / "sample_heatmaps.html")

    print_summary_table(analysis)
    print("\nSaved artifacts:")
    print(f"  Parquet runs:   {runs_pq}")
    print(f"  Parquet tokens: {tokens_pq}")
    print(f"  DuckDB summary: {out_dir / 'summary.json'}")
    print(f"  Diagnostics PNG:{png_path}")
    print(f"  HTML Heatmaps:  {html_path}")


if __name__ == "__main__":
    main()
