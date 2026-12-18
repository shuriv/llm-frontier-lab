"""Minimalist late-2026 PyTorch RLVR engine (Dr.GRPO + DAPO + SAPO + 80/20 High-Entropy + Equal-Budget Tree-GRPO).

Built cleanly on pure PyTorch without heavy RL framework magic, directly wired to:
  - `tasks.py` + `verifier.py` (anti-cheat fuzzing sandbox + multi-dimensional compute-budgeted reward)
  - `entropy_profiler.py` (exact Shannon entropy H_t from generation logits + top-20% fork detection)
  - `hf_loader.py` (LiquidAI/LFM3-1.7B, google/gemma-4-E2B-it, Qwen/Qwen3.5-2B, Qwen3-1.7B)

Implemented papers / verified late-2025 & 2026 formulations:
  1. Vanilla GRPO (baseline): symmetric clip [0.8, 1.2], std-normalized advantage, per-seq 1/T_i mean.
  2. Dr. GRPO ("GRPO Done Right"): removes std division bias -> A_i = r_i - mean(r_G).
  3. DAPO: decoupled Clip-Higher [1 - eps_low, 1 + eps_high] = [0.80, 1.28], global token-level loss,
     Dynamic Sampling skipping zero-variance 0/G and G/G groups + auto-curriculum difficulty scaling.
  4. SAPO (Qwen Team, arXiv:2511.20347): smooth temperature-gated sigmoid trust region replacing
     brittle hard clipping:
       f_{i,t}(r) = sigmoid(tau_{i,t} * (r - 1)) * (4 / tau_{i,t}),  df/dr|_{r=1} = 1
       tau_{i,t} = tau_pos if A_{i,t} > 0 else tau_neg  (tau_neg > tau_pos)
  5. Beyond the 80/20 Rule: restricts policy gradient updates exclusively to top-20% high-entropy
     forking tokens (H_t >= quantile_0.80(H)).
  6. Equal-Budget Tree-GRPO: generates (G/2) pilot stems, finds the peak-entropy fork token t*
     from the rollout's own logits (0 extra forward passes), branches 2 continuations from [:t*],
     and assigns step-level Monte Carlo prefix-vs-suffix credit (exact equal leaf count G).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .config import RLVRConfig, load_rlvr_config
from .entropy_profiler import (
    _compute_step_metrics_from_logits,
    _quantile,
    select_top_fork_positions,
)
from .formatting import render_prefix
from .hf_loader import load_hf_model, load_hf_tokenizer
from .rw_opd import SimpleByteTokenizer, TinyCausalLM, extract_response_logprobs
from .tasks import AlgorithmicTask, select_tasks
from .verifier import VerificationResult, verify_solution


@dataclass
class RLVRGroupRollout:
    """One prompt's G rollouts (either flat or equal-budget tree-forked) ready for policy update."""

    task_id: str
    difficulty: str
    difficulty_scale: float
    prompt_ids: list[int]
    response_ids: list[list[int]]
    old_logprobs: list[list[float]]
    entropies: list[list[float]]
    rewards: list[float]
    verifications: list[VerificationResult]
    # For tree_fork rollouts: stem_ids[i] groups siblings sharing prefix up to fork_positions[i]
    stem_ids: list[int] | None = None
    fork_positions: list[int] | None = None


# ---------------------------------------------------------------------------
# Pure Mathematical Primitives (100% unit-tested independently)
# ---------------------------------------------------------------------------

def compute_group_advantages(
    rewards: list[float],
    *,
    use_std_norm: bool = False,
    eps: float = 1e-6,
) -> list[float]:
    """Compute scalar per-response advantages: Vanilla GRPO (std-norm) vs Dr. GRPO (unbiased mean-centered)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    if not use_std_norm:
        # Dr. GRPO: removes question-difficulty std distortion
        return [float(r - mean_r) for r in rewards]
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in rewards]
    return [float((r - mean_r) / (std_r + eps)) for r in rewards]


def compute_tree_token_advantages(
    rewards: list[float],
    response_lens: list[int],
    stem_ids: list[int],
    fork_positions: list[int],
    *,
    alpha: float = 0.5,
    use_std_norm: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-token Monte Carlo prefix-vs-suffix advantages for Equal-Budget Tree-GRPO.

    - Shared prefix `t < fork_pos`: receives Monte Carlo stem expectation `mean(r_stem) - mean(r_prompt)`.
    - Post-fork suffix `t >= fork_pos`: receives sibling-contrastive advantage
      `(r_branch - mean(r_stem)) + alpha * (r_branch - mean(r_prompt))`, isolating credit
      precisely to the tokens generated AFTER the high-entropy decision fork t*!
    """
    g = len(rewards)
    t_max = max(max(response_lens), 1)
    adv = torch.zeros((g, t_max), dtype=torch.float32)
    if g == 0:
        return adv

    prompt_mean = sum(rewards) / g
    denom = 1.0
    if use_std_norm:
        var = sum((r - prompt_mean) ** 2 for r in rewards) / g
        std = math.sqrt(var)
        denom = (std + eps) if std >= eps else 1.0

    stem_buckets: dict[int, list[float]] = {}
    for s_id, r in zip(stem_ids, rewards):
        stem_buckets.setdefault(s_id, []).append(r)
    stem_means = {s_id: sum(vals) / len(vals) for s_id, vals in stem_buckets.items()}

    for i in range(g):
        r_len = response_lens[i]
        if r_len <= 0:
            continue
        s_mean = stem_means[stem_ids[i]]
        f_pos = max(0, min(r_len, int(fork_positions[i])))

        prefix_adv = (s_mean - prompt_mean) / denom
        suffix_adv = ((rewards[i] - s_mean) + alpha * (rewards[i] - prompt_mean)) / denom

        if f_pos > 0:
            adv[i, :f_pos] = prefix_adv
        if f_pos < r_len:
            adv[i, f_pos:r_len] = suffix_adv
    return adv


def build_high_entropy_mask(
    entropies: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    quantile: float = 0.80,
    min_fork_entropy: float = 0.30,
) -> torch.Tensor:
    """Build 80/20 High-Entropy Token Mask (Beyond the 80/20 Rule).

    When `quantile <= 0.0`, returns `response_mask` unchanged (full-sequence update).
    When `quantile == 0.80`, retains ONLY the top-20% highest-entropy tokens per batch
    (guaranteed at least 1 token per non-empty sequence so no valid rollout vanishes completely).
    """
    mask = response_mask.float()
    if quantile <= 0.0:
        return mask

    valid_vals = entropies[mask > 0.5]
    if valid_vals.numel() == 0:
        return mask

    q_thresh = float(torch.quantile(valid_vals.float(), min(max(quantile, 0.0), 0.99)).item())
    thresh = max(q_thresh, min_fork_entropy)
    he_mask = ((entropies >= thresh) & (mask > 0.5)).float()

    # Safety fallback: if a sequence has non-zero response tokens but none crossed min_fork_entropy,
    # keep its single highest-entropy token so gradients remain finite and well-scaled.
    for i in range(mask.size(0)):
        if mask[i].sum() > 0 and he_mask[i].sum() == 0:
            seq_ent = torch.where(mask[i] > 0.5, entropies[i], torch.full_like(entropies[i], -1.0))
            best_t = int(torch.argmax(seq_ent).item())
            he_mask[i, best_t] = 1.0
    return he_mask


def compute_rlvr_policy_loss(
    student_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    algo: str = "dapo_drgrpo",
    token_level_loss: bool = True,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact RLVR surrogate loss for `vanilla_grpo`, `dapo_drgrpo`, or `sapo`.

    Args:
        student_logprobs: (B, T) differentiable log pi_theta(y_{i,t} | s_{i,t})
        old_logprobs:     (B, T) detached log pi_old(y_{i,t} | s_{i,t})
        advantages:       (B, T) token-level or broadcast sequence advantages A_{i,t}
        active_mask:      (B, T) 1.0 on tokens receiving gradient (full or top-20% high-entropy), else 0.0
    """
    log_ratio = torch.clamp(student_logprobs.float() - old_logprobs.detach().float(), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.detach().float()
    mask = active_mask.float()

    if algo == "sapo":
        # Qwen Team SAPO (arXiv:2511.20347):
        # f_{i,t}(r) = sigmoid(tau_{i,t} * (r - 1)) * (4 / tau_{i,t}), with f'(1) = 1.0
        tau = torch.where(adv > 0.0, torch.full_like(adv, sapo_tau_pos), torch.full_like(adv, sapo_tau_neg))
        soft_gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
        per_tok_obj = soft_gate * adv
        # Track effective attenuation fraction (how far ratio drifted from 1)
        gated_frac = (((ratio < 0.8) | (ratio > 1.28)).float() * mask).sum() / mask.sum().clamp(min=1.0)
    else:
        # Vanilla GRPO (symmetric clip) or DAPO/Dr.GRPO (asymmetric Clip-Higher [1-0.20, 1+0.28])
        c_lo = 1.0 - clip_low
        c_hi = 1.0 + (clip_low if algo == "vanilla_grpo" else clip_high)
        clipped_ratio = torch.clamp(ratio, min=c_lo, max=c_hi)
        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        per_tok_obj = torch.minimum(surr1, surr2)
        is_clipped = ((ratio < c_lo) & (adv < 0)) | ((ratio > c_hi) & (adv > 0))
        gated_frac = (is_clipped.float() * mask).sum() / mask.sum().clamp(min=1.0)

    if token_level_loss and algo != "vanilla_grpo":
        # DAPO global token-level loss normalization (zero length bias)
        loss = -(per_tok_obj * mask).sum() / mask.sum().clamp(min=1.0)
    else:
        # Per-response 1/|y_i| average, then mean over non-empty sequences
        seq_counts = mask.sum(dim=-1)
        valid_seqs = (seq_counts > 0).float()
        per_seq = (per_tok_obj * mask).sum(dim=-1) / seq_counts.clamp(min=1.0)
        loss = -(per_seq * valid_seqs).sum() / valid_seqs.sum().clamp(min=1.0)

    approx_kl = (0.5 * (log_ratio ** 2) * mask).sum() / mask.sum().clamp(min=1.0)
    metrics = {
        "loss": float(loss.detach().item()),
        "mean_ratio": float(((ratio * mask).sum() / mask.sum().clamp(min=1.0)).detach().item()),
        "clip_or_gate_frac": float(gated_frac.detach().item()),
        "approx_kl": float(approx_kl.detach().item()),
        "active_tokens": float(mask.sum().detach().item()),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Auto-Curriculum Scheduler (Adaptive Difficulty Scaling)
# ---------------------------------------------------------------------------

class AutoCurriculum:
    """Tracks per-task solve streaks and escalates `difficulty_scale` when tasks become too easy (G/G)."""

    def __init__(self, tasks: list[AlgorithmicTask], seed: int = 42) -> None:
        self.tasks = list(tasks)
        self.rng = random.Random(seed)
        self.scale_by_task: dict[str, float] = {t.task_id: 1.0 for t in tasks}
        self.perfect_streak: dict[str, int] = {t.task_id: 0 for t in tasks}
        self.fail_streak: dict[str, int] = {t.task_id: 0 for t in tasks}

    def sample_tasks(self, k: int) -> list[AlgorithmicTask]:
        if k >= len(self.tasks):
            chosen = list(self.tasks)
            self.rng.shuffle(chosen)
            return chosen[:k]
        # Prefer tasks in the sweet spot (neither consistently 0/G nor permanently solved)
        weights = []
        for t in self.tasks:
            if self.perfect_streak[t.task_id] >= 2:
                weights.append(0.5)
            elif self.fail_streak[t.task_id] >= 3:
                weights.append(0.6)
            else:
                weights.append(1.5)
        return self.rng.choices(self.tasks, weights=weights, k=k)

    def update(self, task_id: str, passed_count: int, group_size: int, enabled: bool = True) -> float:
        if not enabled:
            return self.scale_by_task[task_id]
        if passed_count == group_size:
            self.perfect_streak[task_id] += 1
            self.fail_streak[task_id] = 0
            if self.perfect_streak[task_id] >= 2:
                self.scale_by_task[task_id] = min(2.5, round(self.scale_by_task[task_id] + 0.35, 2))
                self.perfect_streak[task_id] = 0
        elif passed_count == 0:
            self.fail_streak[task_id] += 1
            self.perfect_streak[task_id] = 0
        else:
            self.perfect_streak[task_id] = 0
            self.fail_streak[task_id] = 0
        return self.scale_by_task[task_id]


# ---------------------------------------------------------------------------
# Minimalist Pure-PyTorch RLVR Trainer (HF + Toy Backend)
# ---------------------------------------------------------------------------

def _render_rlvr_prompt(tokenizer: Any, task: AlgorithmicTask, mode: str) -> tuple[str, bool]:
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert competitive programmer and systems engineer. "
                "Write clean, fast, standard-library Python code with optimal asymptotic complexity."
            ),
        },
        {"role": "user", "content": task.format_prompt()},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=(mode == "thinking"),
            )
            tail = rendered.rstrip()
            return rendered, (tail.endswith("<think>") or tail.endswith("<|channel>thought"))
        except TypeError:
            pass
    rendered = render_prefix(messages, mode=mode)
    return rendered, rendered.rstrip().endswith("<think>")


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class RLVRTrainer:
    """Clean PyTorch RLVR trainer supporting Flat & Equal-Budget Tree-GRPO rollouts."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        cfg: RLVRConfig,
        tasks: list[AlgorithmicTask],
        device: torch.device | None = None,
        reward_fn: Any | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.tasks = tasks
        self.device = device or next(model.parameters()).device
        self.reward_fn = reward_fn  # Optional custom callable for fast toy tests
        self.curriculum = AutoCurriculum(tasks, seed=cfg.seed)

        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

    @torch.no_grad()
    def _sample_one_completion(
        self,
        prefix_ids: list[int],
        max_new_tokens: int,
        seed: int,
    ) -> tuple[list[int], list[float], list[float]]:
        """Sample a single continuation and return (gen_ids, old_logprobs, entropies) with 0 extra forwards."""
        torch.manual_seed(seed)
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        if isinstance(self.model, TinyCausalLM):
            # Lightweight local toy LM path with exact logits + entropy
            seq = inp
            gen_ids: list[int] = []
            step_logits_list: list[torch.Tensor] = []
            for _ in range(max_new_tokens):
                logits = self.model(seq)[:, -1, :]
                step_logits_list.append(logits.detach())
                probs = torch.softmax(logits.float() / max(self.cfg.temperature, 1e-4), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                gen_ids.append(int(nxt.item()))
                seq = torch.cat([seq, nxt], dim=1)
            logits_tv = torch.cat(step_logits_list, dim=0)
            ent, lp, _, _ = _compute_step_metrics_from_logits(logits_tv, gen_ids)
            return gen_ids, lp, ent

        # Real HuggingFace path (VRAM-safe chunked exact entropy extraction)
        gen_kwargs: dict[str, Any] = {
            "input_ids": inp,
            "max_new_tokens": max_new_tokens,
            "do_sample": self.cfg.temperature > 0.0,
            "pad_token_id": pad_id,
            "return_dict_in_generate": True,
        }
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = eos_id
        if self.cfg.temperature > 0.0:
            gen_kwargs["temperature"] = self.cfg.temperature
            gen_kwargs["top_p"] = self.cfg.top_p

        try:
            out = self.model.generate(output_logits=True, **gen_kwargs)
            step_logits = out.logits
        except TypeError:
            out = self.model.generate(output_scores=True, **gen_kwargs)
            step_logits = out.scores

        gen_ids = out.sequences[0, len(prefix_ids) :].detach().cpu().tolist()
        if eos_id is not None and eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id) + 1]
        t_len = min(len(gen_ids), len(step_logits))
        gen_ids = gen_ids[:t_len]

        entropies: list[float] = []
        logprobs: list[float] = []
        chunk_size = 64
        for start in range(0, t_len, chunk_size):
            end = min(t_len, start + chunk_size)
            chunk = torch.cat([step_logits[i] for i in range(start, end)], dim=0)
            c_ent, c_lp, _, _ = _compute_step_metrics_from_logits(chunk, gen_ids[start:end])
            entropies.extend(c_ent)
            logprobs.extend(c_lp)
            del chunk
        del out, step_logits
        return gen_ids, logprobs, entropies

    def _grade_response(
        self,
        task: AlgorithmicTask,
        resp_ids: list[int],
        starts_in_think: bool,
        fuzz_seed: int,
        difficulty_scale: float,
    ) -> tuple[float, VerificationResult]:
        text = self.tokenizer.decode(resp_ids, skip_special_tokens=False)
        if self.reward_fn is not None:
            r = float(self.reward_fn(task, text, resp_ids))
            dummy_v = VerificationResult(
                task_id=task.task_id,
                passed_all=(r >= 0.5),
                public_pass_rate=1.0 if r >= 0.5 else 0.0,
                edge_pass_rate=1.0 if r >= 0.5 else 0.0,
                fuzz_pass_rate=1.0 if r >= 0.5 else 0.0,
                stress_pass_rate=1.0 if r >= 0.5 else 0.0,
                runtime_ms=1.0,
                peak_alloc_kb=1.0,
                binary_reward=1.0 if r >= 0.5 else 0.0,
                shaped_reward=r,
                correctness_score=r,
                perf_score=1.0 if r >= 0.5 else 0.0,
                cleanliness_score=1.0,
                length_penalty=0.0,
                reward_hack_suspected=False,
                loop_detected=False,
                failure_mode="passed" if r >= 0.5 else "fuzz_fail",
                error_message="",
                extracted_code="",
            )
            return r, dummy_v

        verif_text = text
        if starts_in_think and "<think>" not in verif_text and "<|channel>thought" not in verif_text:
            verif_text = (
                f"<|channel>thought\n{verif_text}" if "<channel|>" in verif_text else f"<think>\n{verif_text}"
            )
        verif = verify_solution(
            task,
            verif_text,
            total_tokens=len(resp_ids),
            fuzz_seed=fuzz_seed,
            difficulty_scale=difficulty_scale,
        )
        reward = verif.binary_reward if self.cfg.reward_mode == "binary" else verif.shaped_reward
        return float(reward), verif

    @torch.no_grad()
    def sample_group(self, task: AlgorithmicTask, step: int) -> RLVRGroupRollout:
        """Sample G rollouts for `task` using either flat sampling or Equal-Budget Tree-GRPO forking."""
        self.model.eval()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = True
        prompt_text, starts_in_think = _render_rlvr_prompt(self.tokenizer, task, self.cfg.mode)
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [0]
        if isinstance(self.model, TinyCausalLM):
            # Keep toy prompt comfortably inside TinyCausalLM.max_len so prompt+response never clips
            max_p = max(16, self.model.max_len - self.cfg.max_new_tokens - 4)
            if len(prompt_ids) > max_p:
                prompt_ids = prompt_ids[-max_p:]

        scale = self.curriculum.scale_by_task[task.task_id]
        fuzz_seed = self.cfg.fuzz_seed + step * 31
        g = max(2, self.cfg.group_size)

        resp_ids_list: list[list[int]] = []
        old_lp_list: list[list[float]] = []
        ent_list: list[list[float]] = []
        rewards: list[float] = []
        verifs: list[VerificationResult] = []
        stem_ids: list[int] | None = None
        fork_positions: list[int] | None = None

        if self.cfg.rollout_strategy == "tree_fork" and g >= 4:
            # Equal-Budget Tree-GRPO: generate (g // 2) pilot stems, fork 1 sibling continuation
            # from the peak-entropy fork token t* of each stem -> EXACT total G leaves!
            n_stems = g // 2
            stem_ids = []
            fork_positions = []
            for s_idx in range(n_stems):
                seed_base = self.cfg.seed + step * 1000 + s_idx * 17
                pilot_ids, pilot_lp, pilot_ent = self._sample_one_completion(
                    prompt_ids, self.cfg.max_new_tokens, seed=seed_base
                )
                r0, v0 = self._grade_response(task, pilot_ids, starts_in_think, fuzz_seed, scale)

                # Pick peak high-entropy fork token t* from the pilot's own logits (0 extra forwards!)
                forks = select_top_fork_positions(
                    pilot_ent,
                    top_k=1,
                    min_pos=min(4, max(1, len(pilot_ids) // 4)),
                    max_pos_frac=0.80,
                    min_entropy=self.cfg.min_fork_entropy,
                )
                t_star = forks[0] if forks else max(1, len(pilot_ids) // 2)
                t_star = min(t_star, max(1, len(pilot_ids) - 1))

                # Keep pilot leaf
                resp_ids_list.append(pilot_ids)
                old_lp_list.append(pilot_lp)
                ent_list.append(pilot_ent)
                rewards.append(r0)
                verifs.append(v0)
                stem_ids.append(s_idx)
                fork_positions.append(t_star)

                # Branch sibling continuation from shared prefix [:t_star]
                rem_tokens = max(8, self.cfg.max_new_tokens - t_star)
                branch_prefix = prompt_ids + pilot_ids[:t_star]
                suf_ids, suf_lp, suf_ent = self._sample_one_completion(
                    branch_prefix, rem_tokens, seed=seed_base + 1
                )
                full_branch_ids = pilot_ids[:t_star] + suf_ids
                full_branch_lp = pilot_lp[:t_star] + suf_lp
                full_branch_ent = pilot_ent[:t_star] + suf_ent
                r1, v1 = self._grade_response(task, full_branch_ids, starts_in_think, fuzz_seed, scale)

                resp_ids_list.append(full_branch_ids)
                old_lp_list.append(full_branch_lp)
                ent_list.append(full_branch_ent)
                rewards.append(r1)
                verifs.append(v1)
                stem_ids.append(s_idx)
                fork_positions.append(t_star)
        else:
            for r_idx in range(g):
                seed_i = self.cfg.seed + step * 1000 + r_idx * 17
                g_ids, g_lp, g_ent = self._sample_one_completion(
                    prompt_ids, self.cfg.max_new_tokens, seed=seed_i
                )
                rew, ver = self._grade_response(task, g_ids, starts_in_think, fuzz_seed, scale)
                resp_ids_list.append(g_ids)
                old_lp_list.append(g_lp)
                ent_list.append(g_ent)
                rewards.append(rew)
                verifs.append(ver)

        passed_cnt = sum(1 for v in verifs if v.passed_all)
        self.curriculum.update(task.task_id, passed_cnt, len(verifs), enabled=self.cfg.auto_curriculum)

        return RLVRGroupRollout(
            task_id=task.task_id,
            difficulty=task.difficulty,
            difficulty_scale=scale,
            prompt_ids=prompt_ids,
            response_ids=resp_ids_list,
            old_logprobs=old_lp_list,
            entropies=ent_list,
            rewards=rewards,
            verifications=verifs,
            stem_ids=stem_ids,
            fork_positions=fork_positions,
        )

    def _pack_groups(
        self,
        groups: list[RLVRGroupRollout],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack active groups into padded batch tensors + per-token advantages and 80/20 high-entropy masks."""
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0

        full_seqs: list[list[int]] = []
        prompt_lens: list[int] = []
        resp_lens: list[int] = []
        old_lps: list[list[float]] = []
        ents: list[list[float]] = []
        adv_rows: list[torch.Tensor] = []

        for grp in groups:
            g_resp_lens = [len(r) for r in grp.response_ids]
            if grp.stem_ids is not None and grp.fork_positions is not None:
                grp_adv = compute_tree_token_advantages(
                    grp.rewards,
                    g_resp_lens,
                    grp.stem_ids,
                    grp.fork_positions,
                    alpha=self.cfg.tree_fork_alpha,
                    use_std_norm=self.cfg.use_std_norm,
                )
            else:
                scalars = compute_group_advantages(grp.rewards, use_std_norm=self.cfg.use_std_norm)
                t_local = max(max(g_resp_lens), 1)
                grp_adv = torch.zeros((len(scalars), t_local), dtype=torch.float32)
                for idx_s, a_val in enumerate(scalars):
                    grp_adv[idx_s, : g_resp_lens[idx_s]] = a_val

            for i, r_ids in enumerate(grp.response_ids):
                full_seqs.append(grp.prompt_ids + r_ids)
                prompt_lens.append(len(grp.prompt_ids))
                resp_lens.append(len(r_ids))
                old_lps.append(grp.old_logprobs[i])
                ents.append(grp.entropies[i])
                adv_rows.append(grp_adv[i, : len(r_ids)])

        b = len(full_seqs)
        max_len = max(len(s) for s in full_seqs)
        t_max = max(max(resp_lens), 1)

        full_ids = torch.full((b, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((b, max_len), dtype=torch.long)
        old_lp_t = torch.zeros((b, t_max), dtype=torch.float32)
        ent_t = torch.zeros((b, t_max), dtype=torch.float32)
        adv_t = torch.zeros((b, t_max), dtype=torch.float32)
        resp_mask = torch.zeros((b, t_max), dtype=torch.float32)

        for i in range(b):
            seq = full_seqs[i]
            full_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, : len(seq)] = 1
            r_len = resp_lens[i]
            if r_len > 0:
                old_lp_t[i, :r_len] = torch.tensor(old_lps[i][:r_len], dtype=torch.float32)
                ent_t[i, :r_len] = torch.tensor(ents[i][:r_len], dtype=torch.float32)
                adv_t[i, :r_len] = adv_rows[i]
                resp_mask[i, :r_len] = 1.0

        active_mask = build_high_entropy_mask(
            ent_t,
            resp_mask,
            quantile=self.cfg.entropy_mask_quantile,
            min_fork_entropy=self.cfg.min_fork_entropy,
        )
        return full_ids, attn_mask, prompt_lens, resp_lens, old_lp_t, adv_t, active_mask, ent_t

    def train_step(self, step: int) -> dict[str, Any]:
        """Execute one complete RLVR step: sample -> verify -> filter (Dynamic Sampling) -> micro-batch update."""
        chosen_tasks = self.curriculum.sample_tasks(self.cfg.prompts_per_step)
        all_groups = [self.sample_group(t, step=step) for t in chosen_tasks]

        # Dynamic Sampling (DAPO): skip zero-variance 0/G and G/G groups
        active_groups: list[RLVRGroupRollout] = []
        skipped_zero_var = 0
        for grp in all_groups:
            span = max(grp.rewards) - min(grp.rewards) if grp.rewards else 0.0
            if self.cfg.dynamic_sampling and span < 1e-6:
                skipped_zero_var += 1
            else:
                active_groups.append(grp)

        all_rewards = [r for g in all_groups for r in g.rewards]
        all_verifs = [v for g in all_groups for v in g.verifications]
        all_lens = [len(r) for g in all_groups for r in g.response_ids]
        all_ents = [e for g in all_groups for seq in g.entropies for e in seq]

        base_stats: dict[str, Any] = {
            "step": step,
            "algo": self.cfg.algo,
            "rollout_strategy": self.cfg.rollout_strategy,
            "mean_reward": round(sum(all_rewards) / max(len(all_rewards), 1), 4),
            "pass_rate": round(sum(1 for v in all_verifs if v.passed_all) / max(len(all_verifs), 1), 4),
            "reward_hack_rate": round(
                sum(1 for v in all_verifs if v.reward_hack_suspected) / max(len(all_verifs), 1), 4
            ),
            "loop_rate": round(sum(1 for v in all_verifs if v.loop_detected) / max(len(all_verifs), 1), 4),
            "mean_tokens": round(sum(all_lens) / max(len(all_lens), 1), 1),
            "mean_entropy": round(sum(all_ents) / max(len(all_ents), 1), 4),
            "p80_entropy": round(_quantile(all_ents, 0.80), 4),
            "skipped_zero_var_groups": skipped_zero_var,
            "active_groups": len(active_groups),
            "mean_curriculum_scale": round(
                sum(self.curriculum.scale_by_task.values()) / max(len(self.curriculum.scale_by_task), 1), 2
            ),
        }

        if not active_groups:
            base_stats.update({"loss": 0.0, "grad_norm": 0.0, "clip_or_gate_frac": 0.0, "updated": False})
            return base_stats

        full_ids, attn_mask, p_lens, r_lens, old_lp, adv, active_mask, _ = self._pack_groups(active_groups)
        b = full_ids.size(0)
        mb = max(1, self.cfg.micro_batch_size)
        n_micro = math.ceil(b / mb)

        self.model.train()
        if self.cfg.gradient_checkpointing and hasattr(self.model, "config"):
            self.model.config.use_cache = False
        last_loss = 0.0
        last_gate = 0.0
        last_gnorm = 0.0

        for _ in range(max(1, self.cfg.ppo_epochs)):
            self.optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_gate = 0.0
            for start in range(0, b, mb):
                end = min(b, start + mb)
                sub_ids = full_ids[start:end].to(self.device)
                sub_attn = attn_mask[start:end].to(self.device)
                out = self.model(input_ids=sub_ids, attention_mask=sub_attn)
                logits = out.logits if hasattr(out, "logits") else out
                sub_lp, _ = extract_response_logprobs(logits, sub_ids, p_lens[start:end], r_lens[start:end])

                t_sub = sub_lp.size(1)
                loss, m = compute_rlvr_policy_loss(
                    sub_lp,
                    old_lp[start:end, :t_sub].to(self.device),
                    adv[start:end, :t_sub].to(self.device),
                    active_mask[start:end, :t_sub].to(self.device),
                    algo=self.cfg.algo,
                    token_level_loss=self.cfg.token_level_loss,
                    clip_low=self.cfg.clip_low,
                    clip_high=self.cfg.clip_high,
                    sapo_tau_pos=self.cfg.sapo_tau_pos,
                    sapo_tau_neg=self.cfg.sapo_tau_neg,
                )
                (loss / n_micro).backward()
                acc_loss += m["loss"] / n_micro
                acc_gate += m["clip_or_gate_frac"] / n_micro
                del out, logits, sub_lp, loss

            gnorm = nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.grad_clip_norm)
            self.optimizer.step()
            last_loss = acc_loss
            last_gate = acc_gate
            last_gnorm = float(gnorm.item()) if isinstance(gnorm, torch.Tensor) else float(gnorm)

        _clear_cuda()
        base_stats.update(
            {
                "loss": round(last_loss, 5),
                "grad_norm": round(last_gnorm, 4),
                "clip_or_gate_frac": round(last_gate, 4),
                "updated": True,
            }
        )
        return base_stats


def run_rlvr_training(cfg: RLVRConfig) -> list[dict[str, Any]]:
    """CLI / notebook entry point for running a complete RLVR experiment."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.output_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = select_tasks(difficulties=cfg.difficulties)

    if cfg.backend == "toy":
        tokenizer = SimpleByteTokenizer()
        model = TinyCausalLM(vocab_size=260, d_model=64, n_layers=2, max_len=512)
        device = torch.device("cpu")

        # Deterministic toy reward encouraging diverse byte patterns so gradients are non-trivial
        def _toy_reward(_task: AlgorithmicTask, text: str, ids: list[int]) -> float:
            score = 0.0
            if len(set(ids)) >= max(4, len(ids) // 3):
                score += 0.5
            if sum(ids) % 2 == 0:
                score += 0.5
            return score

        trainer = RLVRTrainer(model, tokenizer, cfg, tasks[:4], device=device, reward_fn=_toy_reward)
    else:
        from peft import LoraConfig as PeftLoraConfig, get_peft_model, prepare_model_for_kbit_training

        tokenizer = load_hf_tokenizer(cfg.student_model)
        model = load_hf_model(
            cfg.student_model,
            load_in_4bit=bool(cfg.lora.enabled and cfg.lora.load_in_4bit),
            fp16=cfg.fp16 and torch.cuda.is_available(),
            bf16=cfg.bf16 and torch.cuda.is_available(),
            device_map="auto",
        )
        if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "config"):
                model.config.use_cache = False
        if cfg.lora.enabled:
            if cfg.lora.load_in_4bit:
                model = prepare_model_for_kbit_training(model)
            targets = (
                cfg.lora.target_modules
                if isinstance(cfg.lora.target_modules, str)
                else list(cfg.lora.target_modules)
            )
            peft_cfg = PeftLoraConfig(
                r=cfg.lora.r,
                lora_alpha=cfg.lora.alpha,
                lora_dropout=cfg.lora.dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=targets,
            )
            model = get_peft_model(model, peft_cfg)
        trainer = RLVRTrainer(model, tokenizer, cfg, tasks)

    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"
    t0 = time.perf_counter()

    print(
        f"=== RLVR Run: {cfg.run_name} | model={cfg.student_model} | algo={cfg.algo} "
        f"| rollout={cfg.rollout_strategy} | entropy_q={cfg.entropy_mask_quantile} "
        f"| reward={cfg.reward_mode} ===",
        flush=True,
    )

    with open(metrics_path, "w", encoding="utf-8") as mf:
        for step in range(1, cfg.steps + 1):
            stats = trainer.train_step(step)
            stats["elapsed_s"] = round(time.perf_counter() - t0, 1)
            history.append(stats)
            mf.write(json.dumps(stats) + "\n")
            mf.flush()

            if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
                print(
                    f"[step {step:3d}/{cfg.steps}] rew={stats['mean_reward']:.3f} "
                    f"pass={stats['pass_rate']:.2f} hack={stats['reward_hack_rate']:.2f} "
                    f"toks={stats['mean_tokens']:5.1f} H={stats['mean_entropy']:.3f} "
                    f"loss={stats['loss']:+.4f} gnorm={stats['grad_norm']:.3f} "
                    f"skip0={stats['skipped_zero_var_groups']} upd={stats['updated']}",
                    flush=True,
                )

            if cfg.backend == "hf" and (step % cfg.save_every == 0 or step == cfg.steps):
                ckpt = out_dir / f"step_{step:04d}"
                model.save_pretrained(ckpt)
                tokenizer.save_pretrained(ckpt)

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B Minimalist Late-2026 PyTorch RLVR Trainer")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_rlvr_config(args.config)
    run_rlvr_training(cfg)


if __name__ == "__main__":
    main()
