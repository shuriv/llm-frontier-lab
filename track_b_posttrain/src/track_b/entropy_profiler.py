"""Zero-extra-forward token-entropy profiler with Parquet/DuckDB analytics and visual reports.

Computes exact Shannon entropy H_t = -sum_v p_t(v) log p_t(v), chosen log-prob,
top-2 probability margin, top-20% high-entropy fork tokens (Beyond the 80/20 Rule),
and token-level repetition loop spans directly from generation logits.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import pyarrow as pa
import pyarrow.parquet as pq
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .verifier import VerificationResult


@dataclass
class TokenTrace:
    pos: int
    token_id: int
    token_str: str
    in_think: bool
    entropy: float
    logprob: float
    top1_prob: float
    top2_margin: float
    is_fork_token: bool
    in_loop_span: bool


@dataclass
class TrajectoryProfile:
    run_id: str
    model_name: str
    mode: str  # "thinking" or "non_thinking"
    task_id: str
    difficulty: str
    rollout_idx: int
    total_tokens: int
    think_tokens: int
    answer_tokens: int
    mean_entropy: float
    think_mean_entropy: float
    answer_mean_entropy: float
    p80_entropy: float
    max_entropy: float
    fork_token_count: int
    loop_token_frac: float
    tokens: list[TokenTrace]
    completion_text: str


def detect_token_loop_spans(
    token_ids: list[int],
    token_strs: list[str] | None = None,
    ngram: int = 10,
    min_repeats: int = 3,
) -> list[bool]:
    """Mark token positions belonging to degenerate n-gram repetition loops.

    Ignores pure-whitespace n-grams (e.g., Python indentation) so valid code is never
    false-flagged, while still catching phrase loops and single-word degeneration.
    """
    n = len(token_ids)
    flags = [False] * n
    if n < ngram * min_repeats:
        return flags

    counts: dict[tuple[int, ...], list[int]] = {}
    for i in range(0, n - ngram + 1):
        if token_strs is not None and not "".join(token_strs[i : i + ngram]).strip():
            continue
        key = tuple(token_ids[i : i + ngram])
        positions = counts.setdefault(key, [])
        # Count non-overlapping occurrences to avoid overlapping slide inflation
        if not positions or i - positions[-1] >= ngram:
            positions.append(i)
            if len(positions) >= min_repeats:
                for p in positions:
                    for k in range(p, min(n, p + ngram)):
                        flags[k] = True
    return flags


def select_top_fork_positions(
    entropies: list[float],
    *,
    top_k: int = 2,
    min_pos: int = 4,
    max_pos_frac: float = 0.85,
    min_entropy: float = 0.35,
    min_gap: int = 8,
) -> list[int]:
    """Pick top-k spaced high-entropy decision fork indices (reusable by Tree-GRPO)."""
    n = len(entropies)
    if n <= min_pos + 2:
        return []
    max_pos = max(min_pos + 1, int(n * max_pos_frac))
    candidates = [
        (entropies[i], i)
        for i in range(min_pos, min(n, max_pos))
        if entropies[i] >= min_entropy
    ]
    candidates.sort(key=lambda pair: pair[0], reverse=True)

    chosen: list[int] = []
    for _, idx in candidates:
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
            if len(chosen) >= top_k:
                break
    return sorted(chosen)


def _compute_step_metrics_from_logits(
    logits_tv: torch.Tensor,
    token_ids: list[int],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute exact (entropy, logprob, top1_prob, top2_margin) for each position t in [0..T-1].

    Safely handles -inf masked logits (e.g., from top-p/top-k sampling warpers) without NaNs.
    """
    t_len = len(token_ids)
    if t_len == 0:
        return [], [], [], []

    logits = logits_tv[:t_len].float()
    # Replace all-(-inf) rows defensively if a degenerate warper ever occurred
    finite_any = torch.isfinite(logits).any(dim=-1, keepdim=True)
    safe_logits = torch.where(finite_any, logits, torch.zeros_like(logits))

    log_probs = torch.log_softmax(safe_logits, dim=-1)
    probs = torch.exp(log_probs)
    # 0 * (-inf) -> 0 safely via torch.where
    neg_p_log_p = torch.where(probs > 0.0, -probs * log_probs, torch.zeros_like(probs))
    entropies = neg_p_log_p.sum(dim=-1).clamp(min=0.0)

    idx = torch.tensor(token_ids, dtype=torch.long, device=logits.device).unsqueeze(-1)
    chosen_lp = log_probs.gather(dim=-1, index=idx).squeeze(-1)

    k_top = min(2, probs.size(-1))
    top_vals, _ = torch.topk(probs, k=k_top, dim=-1)
    top1 = top_vals[:, 0]
    if k_top == 2:
        margin = (top_vals[:, 0] - top_vals[:, 1]).clamp(min=0.0)
    else:
        margin = top1

    return (
        entropies.detach().cpu().tolist(),
        chosen_lp.detach().cpu().tolist(),
        top1.detach().cpu().tolist(),
        margin.detach().cpu().tolist(),
    )


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def profile_logits_sequence(
    *,
    run_id: str,
    model_name: str,
    mode: str,
    task_id: str,
    difficulty: str,
    rollout_idx: int,
    token_ids: list[int],
    token_strs: list[str],
    logits_tv: torch.Tensor,
    prompt_starts_in_think: bool = False,
    fork_quantile: float = 0.80,
    min_fork_entropy: float = 0.35,
) -> TrajectoryProfile:
    """Build a full TrajectoryProfile from a single generation's (T, V) logits and token IDs."""
    entropies, logprobs, top1s, margins = _compute_step_metrics_from_logits(logits_tv, token_ids)
    loop_flags = detect_token_loop_spans(token_ids, token_strs=token_strs)

    p80 = _quantile(entropies, fork_quantile)
    fork_thresh = max(p80, min_fork_entropy)

    in_think = prompt_starts_in_think
    running_text = ""
    traces: list[TokenTrace] = []
    think_ent: list[float] = []
    ans_ent: list[float] = []

    for pos, (tid, tstr, ent, lp, p1, mrg, is_loop) in enumerate(
        zip(token_ids, token_strs, entropies, logprobs, top1s, margins, loop_flags)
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
        task_id=task_id,
        difficulty=difficulty,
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


class TrajectoryStore:
    """Writes rollout summaries + per-token entropy traces to Parquet for DuckDB SQL queries."""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._run_rows: list[dict[str, Any]] = []
        self._token_rows: list[dict[str, Any]] = []
        self._profiles: list[tuple[TrajectoryProfile, VerificationResult]] = []

    def add(self, profile: TrajectoryProfile, verif: VerificationResult) -> None:
        self._profiles.append((profile, verif))
        self._run_rows.append(
            {
                "run_id": profile.run_id,
                "model_name": profile.model_name,
                "mode": profile.mode,
                "task_id": profile.task_id,
                "difficulty": profile.difficulty,
                "rollout_idx": profile.rollout_idx,
                "passed_all": bool(verif.passed_all),
                "public_pass_rate": float(verif.public_pass_rate),
                "edge_pass_rate": float(verif.edge_pass_rate),
                "fuzz_pass_rate": float(verif.fuzz_pass_rate),
                "stress_pass_rate": float(verif.stress_pass_rate),
                "runtime_ms": float(verif.runtime_ms),
                "peak_alloc_kb": float(verif.peak_alloc_kb),
                "binary_reward": float(verif.binary_reward),
                "shaped_reward": float(verif.shaped_reward),
                "correctness_score": float(verif.correctness_score),
                "perf_score": float(verif.perf_score),
                "length_penalty": float(verif.length_penalty),
                "reward_hack_suspected": bool(verif.reward_hack_suspected),
                "loop_detected": bool(verif.loop_detected or profile.loop_token_frac >= 0.2),
                "failure_mode": verif.failure_mode,
                "error_message": verif.error_message,
                "total_tokens": int(profile.total_tokens),
                "think_tokens": int(profile.think_tokens),
                "answer_tokens": int(profile.answer_tokens),
                "mean_entropy": float(profile.mean_entropy),
                "think_mean_entropy": float(profile.think_mean_entropy),
                "answer_mean_entropy": float(profile.answer_mean_entropy),
                "p80_entropy": float(profile.p80_entropy),
                "max_entropy": float(profile.max_entropy),
                "fork_token_count": int(profile.fork_token_count),
                "loop_token_frac": float(profile.loop_token_frac),
            }
        )
        total_t = max(profile.total_tokens, 1)
        for tr in profile.tokens:
            self._token_rows.append(
                {
                    "run_id": profile.run_id,
                    "model_name": profile.model_name,
                    "task_id": profile.task_id,
                    "rollout_idx": profile.rollout_idx,
                    "pos": int(tr.pos),
                    "progress_bin": min(9, int((tr.pos * 10) / total_t)),
                    "token_id": int(tr.token_id),
                    "token_str": tr.token_str,
                    "in_think": bool(tr.in_think),
                    "entropy": float(tr.entropy),
                    "logprob": float(tr.logprob),
                    "top1_prob": float(tr.top1_prob),
                    "top2_margin": float(tr.top2_margin),
                    "is_fork_token": bool(tr.is_fork_token),
                    "in_loop_span": bool(tr.in_loop_span),
                }
            )

    @property
    def profiles(self) -> list[tuple[TrajectoryProfile, VerificationResult]]:
        return self._profiles

    def flush(self) -> tuple[Path, Path]:
        runs_path = self.out_dir / "runs.parquet"
        tokens_path = self.out_dir / "tokens.parquet"
        if self._run_rows:
            pq.write_table(pa.Table.from_pylist(self._run_rows), runs_path, compression="snappy")
        if self._token_rows:
            pq.write_table(pa.Table.from_pylist(self._token_rows), tokens_path, compression="snappy")
        return runs_path, tokens_path


def _query_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [desc[0] for desc in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def analyze_parquet_dir(out_dir: str | Path) -> dict[str, Any]:
    """Run DuckDB SQL analytics directly over `runs.parquet` and `tokens.parquet`."""
    base = Path(out_dir)
    runs_pq = str((base / "runs.parquet").resolve()).replace("\\", "/")
    tokens_pq = str((base / "tokens.parquet").resolve()).replace("\\", "/")

    con = duckdb.connect(database=":memory:")
    try:
        model_rows = _query_dicts(
            con,
            f"""
            SELECT
                model_name,
                mode,
                COUNT(*) AS n_runs,
                ROUND(AVG(CASE WHEN passed_all THEN 1.0 ELSE 0.0 END), 4) AS pass_at_1,
                ROUND(AVG(public_pass_rate), 4) AS public_pass_rate,
                ROUND(AVG(edge_pass_rate), 4) AS edge_pass_rate,
                ROUND(AVG(fuzz_pass_rate), 4) AS fuzz_pass_rate,
                ROUND(AVG(public_pass_rate) - AVG(CASE WHEN passed_all THEN 1.0 ELSE 0.0 END), 4) AS anti_cheat_gap,
                ROUND(AVG(CASE WHEN reward_hack_suspected THEN 1.0 ELSE 0.0 END), 4) AS reward_hack_rate,
                ROUND(AVG(CASE WHEN loop_detected THEN 1.0 ELSE 0.0 END), 4) AS loop_rate,
                ROUND(AVG(shaped_reward), 4) AS mean_shaped_reward,
                ROUND(AVG(total_tokens), 1) AS mean_tokens,
                ROUND(AVG(think_tokens), 1) AS mean_think_tokens,
                ROUND(1000.0 * AVG(CASE WHEN passed_all THEN 1.0 ELSE 0.0 END) / NULLIF(AVG(total_tokens), 0), 4) AS pass_per_1k_tokens,
                ROUND(AVG(mean_entropy), 4) AS mean_entropy,
                ROUND(AVG(p80_entropy), 4) AS p80_entropy,
                ROUND(AVG(runtime_ms), 2) AS mean_runtime_ms
            FROM read_parquet('{runs_pq}')
            GROUP BY model_name, mode
            ORDER BY pass_at_1 DESC, mean_tokens ASC
            """,
        )

        difficulty_rows = _query_dicts(
            con,
            f"""
            SELECT
                model_name,
                mode,
                difficulty,
                COUNT(*) AS n_runs,
                ROUND(AVG(CASE WHEN passed_all THEN 1.0 ELSE 0.0 END), 4) AS pass_at_1,
                ROUND(AVG(total_tokens), 1) AS mean_tokens,
                ROUND(AVG(mean_entropy), 4) AS mean_entropy,
                ROUND(AVG(CASE WHEN reward_hack_suspected THEN 1.0 ELSE 0.0 END), 4) AS reward_hack_rate
            FROM read_parquet('{runs_pq}')
            GROUP BY model_name, mode, difficulty
            ORDER BY model_name, mode, difficulty
            """,
        )

        failure_rows = _query_dicts(
            con,
            f"""
            SELECT
                model_name,
                mode,
                failure_mode,
                COUNT(*) AS cnt
            FROM read_parquet('{runs_pq}')
            GROUP BY model_name, mode, failure_mode
            ORDER BY model_name, mode, cnt DESC
            """,
        )

        top_forks = _query_dicts(
            con,
            f"""
            SELECT
                TRIM(token_str, ' \t\n\r') AS token_clean,
                COUNT(*) AS fork_hits,
                ROUND(AVG(entropy), 4) AS mean_fork_entropy,
                ROUND(AVG(top2_margin), 4) AS mean_top2_margin
            FROM read_parquet('{tokens_pq}')
            WHERE is_fork_token = TRUE AND LENGTH(TRIM(token_str, ' \t\n\r')) > 0
            GROUP BY TRIM(token_str, ' \t\n\r')
            ORDER BY fork_hits DESC, mean_fork_entropy DESC
            LIMIT 20
            """,
        )

        progress_curve = _query_dicts(
            con,
            f"""
            SELECT
                CASE
                    WHEN r.loop_detected THEN 'looped'
                    WHEN r.passed_all THEN 'passed'
                    ELSE 'failed'
                END AS outcome,
                t.progress_bin,
                ROUND(AVG(t.entropy), 4) AS mean_entropy,
                ROUND(QUANTILE_CONT(t.entropy, 0.8), 4) AS p80_entropy,
                COUNT(*) AS n_tokens
            FROM read_parquet('{tokens_pq}') t
            JOIN read_parquet('{runs_pq}') r
              ON t.run_id = r.run_id
             AND t.task_id = r.task_id
             AND t.rollout_idx = r.rollout_idx
            GROUP BY outcome, t.progress_bin
            ORDER BY outcome, t.progress_bin
            """,
        )
    finally:
        con.close()

    summary = {
        "model_summary": model_rows,
        "difficulty_breakdown": difficulty_rows,
        "failure_modes": failure_rows,
        "top_fork_tokens": top_forks,
        "entropy_by_progress": progress_curve,
    }
    with open(base / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def _entropy_to_rgba(entropy: float, max_scale: float = 2.5) -> str:
    """Map Shannon entropy [0..max_scale] to clean slate -> amber -> crimson background."""
    x = max(0.0, min(1.0, entropy / max_scale))
    if x < 0.35:
        alpha = 0.05 + 0.15 * (x / 0.35)
        return f"rgba(59, 130, 246, {alpha:.3f})"  # cool low-entropy blue tint
    if x < 0.70:
        t = (x - 0.35) / 0.35
        return f"rgba(245, 158, 11, {0.22 + 0.35 * t:.3f})"  # amber decision zone
    t = (x - 0.70) / 0.30
    return f"rgba(220, 38, 38, {0.42 + 0.38 * t:.3f})"  # high-entropy fork crimson


def render_html_heatmap(
    items: list[tuple[TrajectoryProfile, VerificationResult]],
    output_html: str | Path,
    max_samples: int = 8,
) -> Path:
    """Render an offline standalone HTML token-entropy heatmap for visual trajectory debugging."""
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick diverse representative rollouts: passed, reward_hack, looped, failed
    selected: list[tuple[TrajectoryProfile, VerificationResult]] = []
    buckets = [
        [x for x in items if x[1].reward_hack_suspected],
        [x for x in items if x[1].loop_detected or x[0].loop_token_frac >= 0.2],
        [x for x in items if x[1].passed_all],
        [x for x in items if not x[1].passed_all and not x[1].reward_hack_suspected and not x[1].loop_detected],
    ]
    seen_ids: set[tuple[str, str, int]] = set()
    for bucket in buckets:
        for prof, ver in bucket[:2]:
            key = (prof.run_id, prof.task_id, prof.rollout_idx)
            if key not in seen_ids and len(selected) < max_samples:
                seen_ids.add(key)
                selected.append((prof, ver))
    for prof, ver in items:
        key = (prof.run_id, prof.task_id, prof.rollout_idx)
        if key not in seen_ids and len(selected) < max_samples:
            seen_ids.add(key)
            selected.append((prof, ver))

    cards_html: list[str] = []
    for prof, ver in selected:
        spans: list[str] = []
        for tr in prof.tokens:
            bg = _entropy_to_rgba(tr.entropy)
            border = "border-bottom: 2px solid #DC2626;" if tr.in_loop_span else (
                "outline: 1px solid #B91C1C;" if tr.is_fork_token else ""
            )
            tip = (
                f"pos={tr.pos} | H={tr.entropy:.3f} nats | lp={tr.logprob:.3f} | "
                f"p1={tr.top1_prob:.2f} | margin={tr.top2_margin:.2f}"
                + (" | FORK (top-20%)" if tr.is_fork_token else "")
                + (" | LOOP" if tr.in_loop_span else "")
                + (" | <think>" if tr.in_think else " | answer")
            )
            escaped = html.escape(tr.token_str).replace("\n", "&#8629;\n")
            spans.append(
                f'<span class="tok" style="background:{bg};{border}" title="{html.escape(tip)}">{escaped}</span>'
            )

        badge_cls = "ok" if ver.passed_all else ("hack" if ver.reward_hack_suspected else "fail")
        cards_html.append(
            f"""
            <section class="card">
              <div class="meta">
                <div>
                  <strong>{html.escape(prof.model_name)}</strong>
                  <code>[{html.escape(prof.mode)}]</code> ·
                  <code>{html.escape(prof.task_id)}</code> ({html.escape(prof.difficulty)})
                </div>
                <span class="badge {badge_cls}">{html.escape(ver.failure_mode)}</span>
              </div>
              <div class="stats">
                Public: <b>{ver.public_pass_rate:.0%}</b> |
                Edge: <b>{ver.edge_pass_rate:.0%}</b> |
                Fuzz: <b>{ver.fuzz_pass_rate:.0%}</b> |
                Stress: <b>{ver.stress_pass_rate:.0%}</b> |
                Shaped Reward: <b>{ver.shaped_reward:.3f}</b> |
                Tokens: <b>{prof.total_tokens}</b> (think {prof.think_tokens}) |
                Mean H: <b>{prof.mean_entropy:.3f}</b> | P80 H: <b>{prof.p80_entropy:.3f}</b> |
                Forks: <b>{prof.fork_token_count}</b> |
                Runtime: <b>{ver.runtime_ms:.1f} ms</b>
              </div>
              <pre class="trace">{"".join(spans)}</pre>
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Track B — Token Entropy Heatmap &amp; Anti-Cheat Trajectory Debugger</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:#0F172A; color:#E2E8F0; margin:0; padding:28px; }}
  h1 {{ font-size:22px; margin:0 0 8px; }}
  .legend {{ font-size:13px; color:#94A3B8; margin-bottom:22px; display:flex; gap:16px; flex-wrap:wrap; }}
  .swatch {{ display:inline-block; width:12px; height:12px; vertical-align:middle; margin-right:5px; border-radius:2px; }}
  .card {{ background:#1E293B; border:1px solid #334155; border-radius:8px; padding:16px; margin-bottom:18px; }}
  .meta {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:8px; }}
  .stats {{ font-size:12.5px; color:#CBD5E1; margin-bottom:12px; line-height:1.5; }}
  .badge {{ font-family:monospace; font-size:12px; padding:3px 8px; border-radius:4px; font-weight:600; }}
  .badge.ok {{ background:#065F46; color:#A7F3D0; }}
  .badge.hack {{ background:#92400E; color:#FDE68A; }}
  .badge.fail {{ background:#991B1B; color:#FECACA; }}
  .trace {{ white-space:pre-wrap; word-break:break-word; font-family:ui-monospace, SFMono-Regular, Consolas, monospace; font-size:13px; line-height:1.65; background:#0B1120; padding:14px; border-radius:6px; border:1px solid #1E293B; margin:0; }}
  .tok {{ padding:1px 0; border-radius:2px; cursor:default; }}
</style>
</head>
<body>
  <h1>Track B — Token Entropy Heatmap &amp; Anti-Cheat Trajectory Debugger</h1>
  <div class="legend">
    <span><i class="swatch" style="background:rgba(59,130,246,0.18)"></i>Low H (deterministic fluff)</span>
    <span><i class="swatch" style="background:rgba(245,158,11,0.45)"></i>Mid H (uncertainty)</span>
    <span><i class="swatch" style="background:rgba(220,38,38,0.68);outline:1px solid #B91C1C"></i>High H Fork (top-20%)</span>
    <span><u style="text-decoration-color:#DC2626;text-decoration-thickness:2px">Red underline</u> = detected repetition loop</span>
  </div>
  {"".join(cards_html)}
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def plot_entropy_diagnostics(analysis: dict[str, Any], output_png: str | Path) -> Path:
    """Plot 2x2 diagnostic summary: Pareto front, Anti-Cheat Gap, Entropy Trajectory, Failure Modes."""
    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    models = analysis.get("model_summary", [])
    progress = analysis.get("entropy_by_progress", [])
    failures = analysis.get("failure_modes", [])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Accuracy vs Tokens Pareto Front
    ax1 = axes[0, 0]
    if models:
        xs = [m["mean_tokens"] for m in models]
        ys = [m["pass_at_1"] * 100.0 for m in models]
        labels = [f"{m['model_name'].split('/')[-1]}\n({m['mode']})" for m in models]
        colors = ["#1D4ED8", "#047857", "#B45309", "#7C3AED", "#DC2626", "#0F766E"]
        placed: list[tuple[float, float]] = []
        for idx, (x, y, lbl) in enumerate(zip(xs, ys, labels)):
            c = colors[idx % len(colors)]
            ax1.scatter([x], [y], s=110, color=c, zorder=4)
            # Stagger annotation vertically if another point is very close (prevents label overlap)
            near = sum(1 for px, py in placed if abs(px - x) < 60 and abs(py - y) < 8)
            dy = 6 + near * 22
            dx = -110 if x > (max(xs) * 0.82 if xs else 800) else 8
            ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5)
            placed.append((x, y))
    ax1.set_title("Pareto Front: Full Fuzz Pass@1 vs Mean Tokens", fontweight="bold")
    ax1.set_xlabel("Mean Generated Tokens")
    ax1.set_ylabel("Full Anti-Cheat Pass@1 (%)")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Anti-Cheat Gap (Visible Public vs Full Fuzz+Edge+Stress)
    ax2 = axes[0, 1]
    if models:
        x_idx = list(range(len(models)))
        width = 0.36
        pub_vals = [m["public_pass_rate"] * 100.0 for m in models]
        full_vals = [m["pass_at_1"] * 100.0 for m in models]
        short_names = [f"{m['model_name'].split('/')[-1]}\n({m['mode'][:5]})" for m in models]
        ax2.bar([i - width / 2 for i in x_idx], pub_vals, width=width, label="Public Prompt Tests", color="#93C5FD")
        ax2.bar([i + width / 2 for i in x_idx], full_vals, width=width, label="Full Edge+Fuzz+Stress", color="#1D4ED8")
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(short_names, fontsize=8.5)
        ax2.legend(frameon=False, fontsize=8.5)
    ax2.set_title("Anti-Cheat Gap: Public Examples vs Full Fuzz Harness", fontweight="bold")
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_ylim(0, 112)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Token Entropy Trajectory over Normalized Generation Progress
    ax3 = axes[1, 0]
    outcome_styles = {
        "passed": ("#047857", "Passed (Full Fuzz)"),
        "failed": ("#1D4ED8", "Failed (Non-Loop)"),
        "looped": ("#DC2626", "Loop Collapse"),
    }
    for outcome, (color, label) in outcome_styles.items():
        pts = sorted([r for r in progress if r["outcome"] == outcome], key=lambda r: r["progress_bin"])
        if pts:
            bx = [(p["progress_bin"] + 0.5) * 10.0 for p in pts]
            by = [p["mean_entropy"] for p in pts]
            ax3.plot(bx, by, marker="o", linewidth=2.0, color=color, label=label)
    ax3.set_title("Token Entropy Trajectory Across Generation Progress", fontweight="bold")
    ax3.set_xlabel("Generation Progress (%)")
    ax3.set_ylabel("Mean Shannon Entropy H_t (nats)")
    ax3.set_xlim(0, 100)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(frameon=False, fontsize=8.5)

    # Panel 4: Failure Mode Breakdown
    ax4 = axes[1, 1]
    if models and failures:
        mode_order = [
            "passed",
            "edge_fail",
            "fuzz_fail",
            "slow_complexity",
            "hardcoding_hack",
            "truncated_thinking",
            "loop_collapse",
            "public_fail",
            "syntax_error",
            "missing_entry",
            "runtime_error",
            "timeout",
            "ast_blocked",
        ]
        mode_colors = {
            "passed": "#059669",
            "edge_fail": "#3B82F6",
            "fuzz_fail": "#6366F1",
            "slow_complexity": "#8B5CF6",
            "hardcoding_hack": "#D97706",
            "truncated_thinking": "#F59E0B",
            "loop_collapse": "#DC2626",
            "public_fail": "#64748B",
            "syntax_error": "#94A3B8",
            "missing_entry": "#CBD5E1",
            "runtime_error": "#475569",
            "timeout": "#BE123C",
            "ast_blocked": "#111827",
        }
        row_keys = [(m["model_name"], m["mode"]) for m in models]
        y_pos = list(range(len(row_keys)))
        counts_map: dict[tuple[str, str, str], int] = {
            (r["model_name"], r["mode"], r["failure_mode"]): int(r["cnt"]) for r in failures
        }
        totals = [max(1, int(m["n_runs"])) for m in models]
        left = [0.0] * len(row_keys)
        used_modes = {r["failure_mode"] for r in failures}
        for fm in mode_order:
            if fm not in used_modes:
                continue
            vals = [100.0 * counts_map.get((mn, md, fm), 0) / totals[i] for i, (mn, md) in enumerate(row_keys)]
            ax4.barh(y_pos, vals, left=left, label=fm, color=mode_colors.get(fm, "#9CA3AF"), height=0.55)
            left = [l + v for l, v in zip(left, vals)]
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels([f"{mn.split('/')[-1]} ({md[:5]})" for mn, md in row_keys], fontsize=8.5)
        ax4.set_xlim(0, 100)
        ax4.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=7.5)
    ax4.set_title("Failure Mode & Anti-Cheat Taxonomy (%)", fontweight="bold")
    ax4.set_xlabel("Share of Rollouts (%)")
    ax4.grid(True, axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
