"""Sequential 4-stage Low-VRAM RW-OPD (Reverse-Weighted On-Policy Distillation) engine.

Faithfully implements Phase 4 of plan.md / Nanbeige RW-OPD without requiring an 8xH100 cluster:
  - Hard 1-to-1 tokenizer compatibility check between student and teacher.
  - Stage 1 (Rollout): Student samples y_i (temp=1, top_p=1) and records log pi_{old}(y_{it}|s_{it}).
  - Stage 2 (Teacher Forward): Frozen teacher performs ONE forward pass over (x_i, y_i)
    (with student offloaded from VRAM if sequential_offload=True!) to get log pi_{teacher}(y_{it}|s_{it}).
  - Stage 3 (Judge): Grades y_i against cached y_i^{teacher} -> u_i in [0, 1] ->
    batch min-max r_i -> reverse weight w_i = 1 - r_i (max gradient on failed answers).
  - Stage 4 (1-Step Update): Computes exact RW-OPD loss:
      A_{it} = clip(log pi_{teacher} - log pi_{old}, -10, 10)
      rho_{it}(theta) = exp(log pi_{theta} - log pi_{old})
      L_{RW-OPD}(theta) = - (1 / |B|) sum_i w_i * ( (1 / T_i) sum_t rho_{it}(theta) * A_{it} )
    No PPO clipping, no KL penalty to reference, no entropy bonus; 1 optimizer step per batch.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .config import RWOPDConfig, load_rw_opd_config
from .data_pipeline import RWOPDPrefixRecord, load_prefixes_jsonl
from .judges import BaseJudge, HybridHeuristicJudge, OpenAICompatibleLLMJudge, compute_rw_opd_weights


def verify_tokenizer_match(student_tokenizer: Any, teacher_tokenizer: Any) -> None:
    """Enforce strict 1-to-1 token ID alignment between student and teacher (mandatory for RW-OPD)."""
    s_vocab = student_tokenizer.get_vocab()
    t_vocab = teacher_tokenizer.get_vocab()
    if len(s_vocab) != len(t_vocab):
        raise ValueError(
            f"RW-OPD tokenizer mismatch: student vocab size ({len(s_vocab)}) != teacher ({len(t_vocab)}). "
            "Student and teacher MUST share the exact same tokenizer 1-to-1."
        )
    # Sample deterministic probe strings + verify full vocab dict equality
    if s_vocab != t_vocab:
        raise ValueError(
            "RW-OPD tokenizer mismatch: token-to-id mappings differ between student and teacher!"
        )
    probe = "<think>\nCheck parallel tool calls: {\"a\": 1, \"b\": [2, 3]}\n</think>"
    if student_tokenizer.encode(probe) != teacher_tokenizer.encode(probe):
        raise ValueError("RW-OPD tokenizer mismatch: probe string encoded to different token IDs!")


def extract_response_logprobs(
    logits: torch.Tensor,
    full_ids: torch.Tensor,
    prompt_lens: list[int],
    response_lens: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-token log-probabilities log pi(y_{it} | s_{it}) aligned strictly to response tokens.

    Args:
        logits: (B, L, V) raw model logits
        full_ids: (B, L) concatenated [prompt_ids, response_ids, pad...]
        prompt_lens: prompt length per sample
        response_lens: generated response length T_i per sample
    Returns:
        resp_logprobs: (B, T_max) float32 log-probs for response tokens (0.0 at padded positions)
        resp_mask: (B, T_max) float32 binary mask (1.0 for real response tokens, 0.0 for pad)
    """
    b = full_ids.size(0)
    t_max = max(max(response_lens), 1)
    device = logits.device

    resp_logprobs = torch.zeros((b, t_max), dtype=torch.float32, device=device)
    resp_mask = torch.zeros((b, t_max), dtype=torch.float32, device=device)

    for i in range(b):
        p_len = prompt_lens[i]
        r_len = response_lens[i]
        if r_len <= 0:
            continue
        # Logit at position (p_len - 1 + t) predicts token full_ids[i, p_len + t]
        pred_logits = logits[i, p_len - 1 : p_len - 1 + r_len, :].float()
        target_toks = full_ids[i, p_len : p_len + r_len]
        log_p = nn.functional.log_softmax(pred_logits, dim=-1)
        tok_lp = log_p.gather(dim=-1, index=target_toks.unsqueeze(-1)).squeeze(-1)
        resp_logprobs[i, :r_len] = tok_lp
        resp_mask[i, :r_len] = 1.0

    return resp_logprobs, resp_mask


def compute_rw_opd_loss(
    student_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    weights: torch.Tensor,
    advantage_clip: float = 10.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact RW-OPD objective from plan.md Phase 4 Step 5.

    A_{it} = clip(log pi_teacher(y_{it}|s_{it}) - log pi_old(y_{it}|s_{it}), -clip, +clip)
    rho_{it}(theta) = exp(log pi_theta(y_{it}|s_{it}) - log pi_old(y_{it}|s_{it}))
    L(theta) = - (1 / |B|) sum_i w_i * ( (1 / T_i) sum_t rho_{it}(theta) * A_{it} )

    Strictly NO PPO clipping, NO KL reference penalty, NO entropy bonus.
    """
    raw_adv = (teacher_logprobs.detach() - old_logprobs.detach()).float()
    clipped_adv = torch.clamp(raw_adv, min=-advantage_clip, max=advantage_clip)

    # Importance ratio rho_{it}(theta); numerically 1.0 on 1-step on-policy pass, exact grad = grad log pi_theta
    log_ratio = torch.clamp(student_logprobs.float() - old_logprobs.detach().float(), min=-20.0, max=20.0)
    rho = torch.exp(log_ratio)

    mask = response_mask.float()
    tok_counts = torch.clamp(mask.sum(dim=-1), min=1.0)
    per_seq_obj = (rho * clipped_adv * mask).sum(dim=-1) / tok_counts  # (B,)

    w = weights.detach().float().to(student_logprobs.device)
    loss = -torch.mean(w * per_seq_obj)

    valid_toks = torch.clamp(mask.sum(), min=1.0)
    clip_frac = float((((raw_adv.abs() >= advantage_clip).float() * mask).sum() / valid_toks).item())
    mean_adv = float(((clipped_adv * mask).sum() / valid_toks).item())
    mean_rho = float(((rho.detach() * mask).sum() / valid_toks).item())

    return loss, {
        "rw_opd_loss": float(loss.detach().item()),
        "mean_advantage": mean_adv,
        "clip_frac": clip_frac,
        "mean_rho": mean_rho,
        "mean_weight_w": float(w.mean().item()),
    }


@dataclass
class RolloutBatch:
    prompt_texts: list[str]
    response_texts: list[str]
    cached_teacher_texts: list[str]
    full_ids: torch.Tensor  # (B, L_max) CPU int64
    attention_mask: torch.Tensor  # (B, L_max) CPU int64
    prompt_lens: list[int]
    response_lens: list[int]
    old_logprobs: torch.Tensor  # (B, T_max) CPU float32
    response_mask: torch.Tensor  # (B, T_max) CPU float32


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class TeacherLogprobProvider(ABC):
    @abstractmethod
    def compute_logprobs(self, rollouts: RolloutBatch) -> torch.Tensor:
        """Return teacher per-token log-probs (B, T_max) on CPU in float32."""


class InMemoryModelTeacherProvider(TeacherLogprobProvider):
    """Wraps an already-instantiated PyTorch CausalLM as a frozen teacher (used for tests / dual-GPU)."""

    def __init__(self, model: nn.Module, device: torch.device, sequential_offload: bool = False):
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.sequential_offload = sequential_offload

    @torch.no_grad()
    def compute_logprobs(self, rollouts: RolloutBatch) -> torch.Tensor:
        if self.sequential_offload:
            self.model.to(self.device)
        full_ids = rollouts.full_ids.to(self.device)
        attn_mask = rollouts.attention_mask.to(self.device)
        out = self.model(input_ids=full_ids, attention_mask=attn_mask)
        logits = out.logits if hasattr(out, "logits") else out
        teacher_lp, _ = extract_response_logprobs(
            logits, full_ids, rollouts.prompt_lens, rollouts.response_lens
        )
        result = teacher_lp.detach().cpu()
        if self.sequential_offload:
            self.model.to("cpu")
            _clear_cuda()
        return result


class LocalHFTeacherProvider(TeacherLogprobProvider):
    """Loads a frozen HuggingFace teacher ONLY for Stage 2 forward pass, then frees all VRAM."""

    def __init__(
        self,
        model_name: str,
        load_in_4bit: bool = True,
        fp16: bool = True,
        bf16: bool = False,
        micro_batch_size: int = 2,
    ):
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.fp16 = fp16
        self.bf16 = bf16
        self.micro_batch_size = micro_batch_size

    @torch.no_grad()
    def compute_logprobs(self, rollouts: RolloutBatch) -> torch.Tensor:
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if self.bf16 else (torch.float16 if self.fp16 else torch.float32)
        kwargs: dict[str, Any] = {"trust_remote_code": True, "device_map": "auto"}
        if self.load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            kwargs["torch_dtype"] = dtype

        teacher = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        teacher.eval()
        dev = next(teacher.parameters()).device

        b, t_max = rollouts.old_logprobs.shape
        out_lp = torch.zeros((b, t_max), dtype=torch.float32)

        for start in range(0, b, self.micro_batch_size):
            end = min(b, start + self.micro_batch_size)
            sub_ids = rollouts.full_ids[start:end].to(dev)
            sub_mask = rollouts.attention_mask[start:end].to(dev)
            logits = teacher(input_ids=sub_ids, attention_mask=sub_mask).logits
            sub_lp, _ = extract_response_logprobs(
                logits,
                sub_ids,
                rollouts.prompt_lens[start:end],
                rollouts.response_lens[start:end],
            )
            out_lp[start:end, : sub_lp.size(1)] = sub_lp.detach().cpu()

        del teacher
        _clear_cuda()
        return out_lp


class OpenAICompatibleLogprobProvider(TeacherLogprobProvider):
    """Queries an OpenAI-compatible /completions endpoint with echo=True & logprobs=1 (zero local teacher VRAM!)."""

    def __init__(self, api_base: str, model: str, tokenizer: Any, api_key_env: str = "TEACHER_API_KEY"):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.tokenizer = tokenizer
        self.api_key = os.environ.get(api_key_env, "")

    def compute_logprobs(self, rollouts: RolloutBatch) -> torch.Tensor:
        b, t_max = rollouts.old_logprobs.shape
        out_lp = torch.zeros((b, t_max), dtype=torch.float32)
        for i in range(b):
            p_len = rollouts.prompt_lens[i]
            r_len = rollouts.response_lens[i]
            full_text = rollouts.prompt_texts[i] + rollouts.response_texts[i]
            payload = {
                "model": self.model,
                "prompt": full_text,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
            }
            req = urllib.request.Request(
                url=f"{self.api_base}/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            token_lps = data["choices"][0]["logprobs"]["token_logprobs"]
            # Align last r_len completion tokens
            comp_lps = [float(x if x is not None else -10.0) for x in token_lps[-r_len:]]
            out_lp[i, : len(comp_lps)] = torch.tensor(comp_lps, dtype=torch.float32)
        return out_lp


class SequentialRWOPDTrainer:
    """Orchestrates the 4-stage low-VRAM RW-OPD loop on 1-2 consumer/Kaggle GPUs or CPU."""

    def __init__(
        self,
        student: nn.Module,
        tokenizer: Any,
        teacher_provider: TeacherLogprobProvider,
        judge: BaseJudge,
        cfg: RWOPDConfig,
        device: torch.device | None = None,
    ):
        self.student = student
        self.tokenizer = tokenizer
        self.teacher_provider = teacher_provider
        self.judge = judge
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

    def _move_student(self, target: torch.device | str) -> None:
        if not self.cfg.sequential_offload:
            return
        # Move model (if not quantized device_map='auto') and optimizer states cleanly
        if not getattr(self.student, "is_loaded_in_4bit", False):
            self.student.to(target)
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(target)
        if str(target) == "cpu":
            _clear_cuda()

    @torch.no_grad()
    def stage1_rollout(self, batch: list[RWOPDPrefixRecord]) -> RolloutBatch:
        """Stage 1: Sample on-policy student answers y_i (temp=1, top_p=1) and record old logprobs."""
        self._move_student(self.device)
        self.student.eval()

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        prompt_texts = [rec.prompt_text for rec in batch]
        cached_teacher_texts = [rec.teacher_response for rec in batch]
        response_texts: list[str] = []
        full_seqs: list[list[int]] = []
        prompt_lens: list[int] = []
        response_lens: list[int] = []

        for rec in batch:
            p_ids = self.tokenizer.encode(rec.prompt_text, add_special_tokens=False)
            if len(p_ids) > self.cfg.max_prompt_len:
                p_ids = p_ids[-self.cfg.max_prompt_len :]
            if not p_ids:
                p_ids = [pad_id]
            inp = torch.tensor([p_ids], dtype=torch.long, device=self.device)

            gen = self.student.generate(
                input_ids=inp,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=True,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                pad_token_id=pad_id,
            )
            gen_ids = gen[0].detach().cpu().tolist()
            resp_ids = gen_ids[len(p_ids) :]
            if not resp_ids:
                resp_ids = [pad_id]
                gen_ids = p_ids + resp_ids

            prompt_lens.append(len(p_ids))
            response_lens.append(len(resp_ids))
            full_seqs.append(gen_ids)
            response_texts.append(self.tokenizer.decode(resp_ids, skip_special_tokens=False))

        # Pack padded batch tensor on CPU
        max_len = max(len(s) for s in full_seqs)
        full_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, seq in enumerate(full_seqs):
            full_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, : len(seq)] = 1

        # Compute exact detached log pi_{old}(y_{it} | s_{it}) under current student policy
        b = len(batch)
        t_max = max(max(response_lens), 1)
        old_lp = torch.zeros((b, t_max), dtype=torch.float32)
        resp_mask = torch.zeros((b, t_max), dtype=torch.float32)

        for start in range(0, b, self.cfg.micro_batch_size):
            end = min(b, start + self.cfg.micro_batch_size)
            sub_ids = full_ids[start:end].to(self.device)
            sub_mask = attn_mask[start:end].to(self.device)
            out = self.student(input_ids=sub_ids, attention_mask=sub_mask)
            logits = out.logits if hasattr(out, "logits") else out
            lp, m = extract_response_logprobs(
                logits, sub_ids, prompt_lens[start:end], response_lens[start:end]
            )
            old_lp[start:end, : lp.size(1)] = lp.detach().cpu()
            resp_mask[start:end, : m.size(1)] = m.detach().cpu()

        # Offload student before Stage 2 teacher forward pass!
        self._move_student("cpu")

        return RolloutBatch(
            prompt_texts=prompt_texts,
            response_texts=response_texts,
            cached_teacher_texts=cached_teacher_texts,
            full_ids=full_ids,
            attention_mask=attn_mask,
            prompt_lens=prompt_lens,
            response_lens=response_lens,
            old_logprobs=old_lp,
            response_mask=resp_mask,
        )

    def stage3_judge(self, rollouts: RolloutBatch) -> tuple[list[float], list[float], list[float]]:
        """Stage 3: Score student rollouts vs cached teacher -> u_i -> min-max r_i -> w_i = 1 - r_i."""
        u_scores = [
            self.judge.score(p, y_s, y_t)
            for p, y_s, y_t in zip(rollouts.prompt_texts, rollouts.response_texts, rollouts.cached_teacher_texts)
        ]
        r_scores, w_scores = compute_rw_opd_weights(u_scores)
        return u_scores, r_scores, w_scores

    def stage4_student_step(
        self,
        rollouts: RolloutBatch,
        teacher_logprobs: torch.Tensor,
        weights: list[float],
    ) -> dict[str, float]:
        """Stage 4: Single optimizer step over microbatches using exact RW-OPD loss."""
        self._move_student(self.device)
        self.student.train()
        self.optimizer.zero_grad(set_to_none=True)

        b = rollouts.full_ids.size(0)
        weights_t = torch.tensor(weights, dtype=torch.float32)

        accum_metrics = {
            "rw_opd_loss": 0.0,
            "mean_advantage": 0.0,
            "clip_frac": 0.0,
            "mean_rho": 0.0,
            "mean_weight_w": 0.0,
        }

        for start in range(0, b, self.cfg.micro_batch_size):
            end = min(b, start + self.cfg.micro_batch_size)
            frac = (end - start) / float(b)

            sub_ids = rollouts.full_ids[start:end].to(self.device)
            sub_mask = rollouts.attention_mask[start:end].to(self.device)
            out = self.student(input_ids=sub_ids, attention_mask=sub_mask)
            logits = out.logits if hasattr(out, "logits") else out

            stud_lp, r_mask = extract_response_logprobs(
                logits,
                sub_ids,
                rollouts.prompt_lens[start:end],
                rollouts.response_lens[start:end],
            )
            t_len = stud_lp.size(1)
            old_lp = rollouts.old_logprobs[start:end, :t_len].to(self.device)
            teach_lp = teacher_logprobs[start:end, :t_len].to(self.device)

            mb_loss, mb_stats = compute_rw_opd_loss(
                student_logprobs=stud_lp,
                old_logprobs=old_lp,
                teacher_logprobs=teach_lp,
                response_mask=r_mask,
                weights=weights_t[start:end],
                advantage_clip=self.cfg.advantage_clip,
            )
            (mb_loss * frac).backward()

            for k in accum_metrics:
                accum_metrics[k] += mb_stats[k] * frac

        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.grad_clip_norm))
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        accum_metrics["grad_norm"] = grad_norm
        return accum_metrics

    def train(self, prefixes: list[RWOPDPrefixRecord]) -> list[dict[str, float]]:
        """Execute full RW-OPD training run (typically 60-100 steps)."""
        if not prefixes:
            raise ValueError("RW-OPD prefix dataset is empty!")

        rng = random.Random(self.cfg.seed)
        run_dir = Path(self.cfg.output_dir) / self.cfg.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "rw_opd_metrics.jsonl"

        history: list[dict[str, float]] = []
        with open(log_path, "w", encoding="utf-8") as log_f:
            for step in range(1, self.cfg.steps + 1):
                batch = [rng.choice(prefixes) for _ in range(self.cfg.batch_size)]

                # Stage 1: Student rollout -> offload
                rollouts = self.stage1_rollout(batch)
                # Stage 2: Frozen teacher single forward pass -> free VRAM
                teacher_lp = self.teacher_provider.compute_logprobs(rollouts)
                # Stage 3: Judge vs cached teacher -> reverse weight w_i = 1 - r_i
                u_scores, _, w_scores = self.stage3_judge(rollouts)
                # Stage 4: Single RW-OPD optimizer step on student
                step_stats = self.stage4_student_step(rollouts, teacher_lp, w_scores)

                step_stats["step"] = float(step)
                step_stats["mean_judge_u"] = float(sum(u_scores) / max(len(u_scores), 1))
                step_stats["mean_resp_len"] = float(sum(rollouts.response_lens) / max(len(rollouts.response_lens), 1))

                log_f.write(json.dumps(step_stats) + "\n")
                log_f.flush()
                history.append(step_stats)

                if step == 1 or step % self.cfg.log_every == 0 or step == self.cfg.steps:
                    print(
                        f"[RW-OPD step {step:3d}/{self.cfg.steps}] "
                        f"loss={step_stats['rw_opd_loss']:.4f} adv={step_stats['mean_advantage']:.3f} "
                        f"u={step_stats['mean_judge_u']:.3f} w={step_stats['mean_weight_w']:.3f} "
                        f"clip={step_stats['clip_frac']:.2%} gnorm={step_stats['grad_norm']:.3f}"
                    )

                if self.cfg.save_every > 0 and step % self.cfg.save_every == 0 and hasattr(self.student, "save_pretrained"):
                    ckpt_dir = run_dir / f"ckpt_step_{step}"
                    self.student.save_pretrained(ckpt_dir)
                    self.tokenizer.save_pretrained(ckpt_dir)

        if hasattr(self.student, "save_pretrained"):
            final_dir = run_dir / "final"
            self.student.save_pretrained(final_dir)
            self.tokenizer.save_pretrained(final_dir)

        return history


# ---------------------------------------------------------------------------
# Lightweight zero-download Toy CausalLM + ByteTokenizer for local RTX 3050m / CPU tests
# ---------------------------------------------------------------------------


class SimpleByteTokenizer:
    """Zero-dependency deterministic byte-level tokenizer (vocab=260) for local testing."""

    def __init__(self):
        self.pad_token_id = 256
        self.eos_token_id = 257
        self.bos_token_id = 258
        self._vocab = {f"<byte_{i}>": i for i in range(256)}
        self._vocab["<pad>"] = 256
        self._vocab["<eos>"] = 257
        self._vocab["<bos>"] = 258

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = bytes(i for i in ids if 0 <= i < 256)
        return raw.decode("utf-8", errors="replace")


class TinyCausalLM(nn.Module):
    """Minimal Transformer CausalLM (~400K params) for fast local CUDA/CPU verification of RW-OPD."""

    def __init__(self, vocab_size: int = 260, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, max_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        del attention_mask
        b, t = input_ids.shape
        t = min(t, self.max_len)
        input_ids = input_ids[:, :t]
        pos_ids = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        h = self.emb(input_ids) + self.pos(pos_ids)
        causal_mask = torch.triu(torch.ones((t, t), device=input_ids.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=causal_mask)
        return self.head(self.ln(h))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 1.0,
        pad_token_id: int = 256,
    ) -> torch.Tensor:
        del pad_token_id
        seq = input_ids
        for _ in range(max_new_tokens):
            ctx = seq[:, -self.max_len :]
            logits = self.forward(ctx)[:, -1, :] / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            if do_sample:
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    mask = (cdf - sorted_p) > top_p
                    sorted_p[mask] = 0.0
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True)
                    choice = torch.multinomial(sorted_p, num_samples=1)
                    next_tok = sorted_idx.gather(-1, choice)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(probs, dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=-1)
        return seq


def run_rw_opd_from_config(cfg: RWOPDConfig) -> list[dict[str, float]]:
    """CLI entrypoint wiring student, teacher provider, tokenizer guard, judge, and trainer."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    prefixes = load_prefixes_jsonl(cfg.prefixes_jsonl)

    if cfg.judge_backend == "openai_api":
        judge: BaseJudge = OpenAICompatibleLLMJudge(
            api_base=cfg.judge_api_base, model=cfg.judge_model, api_key_env=cfg.judge_api_key_env
        )
    else:
        judge = HybridHeuristicJudge()

    if cfg.teacher_backend == "toy":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = SimpleByteTokenizer()
        verify_tokenizer_match(tok, SimpleByteTokenizer())
        student = TinyCausalLM().to(dev)
        teacher_model = TinyCausalLM()
        teacher_provider: TeacherLogprobProvider = InMemoryModelTeacherProvider(
            teacher_model, device=dev, sequential_offload=cfg.sequential_offload
        )
        trainer = SequentialRWOPDTrainer(student, tok, teacher_provider, judge, cfg, device=dev)
        return trainer.train(prefixes)

    from transformers import AutoTokenizer

    from .sft import load_hf_model_with_optional_lora

    # Verify 1-to-1 tokenizer match BEFORE loading gigabytes of weights!
    student_tok = AutoTokenizer.from_pretrained(cfg.student_model, trust_remote_code=True)
    teacher_tok = AutoTokenizer.from_pretrained(cfg.teacher_model, trust_remote_code=True)
    verify_tokenizer_match(student_tok, teacher_tok)

    student, tokenizer = load_hf_model_with_optional_lora(
        cfg.student_model,
        cfg.lora,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        bf16=cfg.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=True,
    )

    if cfg.teacher_backend == "openai_api":
        teacher_provider = OpenAICompatibleLogprobProvider(
            api_base=cfg.teacher_api_base,
            model=cfg.teacher_model,
            tokenizer=tokenizer,
            api_key_env=cfg.teacher_api_key_env,
        )
    else:
        teacher_provider = LocalHFTeacherProvider(
            model_name=cfg.teacher_model,
            load_in_4bit=cfg.teacher_load_in_4bit,
            fp16=cfg.fp16,
            bf16=cfg.bf16,
            micro_batch_size=cfg.micro_batch_size,
        )

    trainer = SequentialRWOPDTrainer(student, tokenizer, teacher_provider, judge, cfg)
    return trainer.train(prefixes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sequential Low-VRAM RW-OPD training.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_rw_opd_config(args.config)
    run_rw_opd_from_config(cfg)


if __name__ == "__main__":
    main()
