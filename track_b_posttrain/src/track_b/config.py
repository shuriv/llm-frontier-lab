"""Configuration dataclasses and YAML loaders for Track B post-training."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataPipelineConfig:
    hybrid_modes: tuple[str, ...] = ("thinking", "non_thinking", "cross_mode")
    mode_weights: tuple[float, ...] = (0.5, 0.25, 0.25)
    include_parallel_tool_calls: bool = True
    teacher_min_score: float = 0.8
    student_max_score: float = 0.2
    keep_inter_turn_loops: bool = True
    keep_tool_error_recovery: bool = True
    seed: int = 42


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    load_in_4bit: bool = False  # Enable QLoRA (NF4) on Kaggle 2xT4 for 7B-9B models
    target_modules: tuple[str, ...] | str = "all-linear"  # Adapts GQA + Gated DeltaNet + MLP cleanly


@dataclass
class SFTConfig:
    run_name: str = "sft_3b"
    output_dir: str = "runs"
    student_model: str = "Qwen/Qwen2.5-3B-Instruct"
    train_jsonl: str = "data/sft_train.jsonl"
    max_seq_len: int = 2048
    epochs: int = 1
    max_steps: int = 500
    batch_size: int = 2
    grad_accum_steps: int = 8
    learning_rate: float = 2.0e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip_norm: float = 1.0
    gradient_checkpointing: bool = True
    bf16: bool = False  # T4 does not have native bf16; use fp16 on T4, bf16 on Ampere/Hopper
    fp16: bool = True
    log_every: int = 10
    save_every: int = 200
    seed: int = 42
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class RWOPDConfig:
    run_name: str = "rw_opd_3b"
    output_dir: str = "runs"
    student_model: str = "Qwen/Qwen2.5-3B-Instruct"
    teacher_model: str = "Qwen/Qwen2.5-14B-Instruct"
    teacher_backend: str = "local_hf"  # "local_hf", "openai_api", or "toy"
    teacher_api_base: str = ""
    teacher_api_key_env: str = "TEACHER_API_KEY"
    teacher_load_in_4bit: bool = True  # Fits 14B-32B frozen teacher across Kaggle 2xT4
    judge_backend: str = "heuristic"  # "heuristic" or "openai_api"
    judge_api_base: str = ""
    judge_model: str = ""
    judge_api_key_env: str = "JUDGE_API_KEY"
    prefixes_jsonl: str = "data/rw_opd_prefixes.jsonl"
    sequential_offload: bool = True  # Frees student VRAM before loading teacher forward pass
    steps: int = 80  # RW-OPD converges in ~60-100 steps!
    batch_size: int = 8
    micro_batch_size: int = 2
    max_prompt_len: int = 1536
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    advantage_clip: float = 10.0  # Exact clip([-10, 10]) from RW-OPD spec
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    fp16: bool = True
    bf16: bool = False
    log_every: int = 5
    save_every: int = 20
    seed: int = 42
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class RLVRConfig:
    run_name: str = "rlvr_lfm3_1.7b"
    output_dir: str = "runs"
    student_model: str = "LiquidAI/LFM3-1.7B"
    backend: str = "hf"  # "hf" or "toy"
    # Algorithm switches (enables clean 3-way late-2026 ablation on equal rollout budget)
    algo: str = "dapo_drgrpo"  # "vanilla_grpo", "dapo_drgrpo", "sapo"
    rollout_strategy: str = "flat"  # "flat" or "tree_fork" (Equal-Budget Tree-GRPO)
    reward_mode: str = "shaped"  # "binary" or "shaped" (anti-cheat + perf + compute-budgeted)
    use_std_norm: bool = False  # False = Dr. GRPO (unbiased), True = Vanilla GRPO
    token_level_loss: bool = True  # True = DAPO global token normalization, False = per-seq 1/T_i
    clip_low: float = 0.20
    clip_high: float = 0.28  # DAPO Clip-Higher against entropy collapse
    sapo_tau_pos: float = 1.0  # SAPO smooth sigmoid gate temperature (A > 0)
    sapo_tau_neg: float = 1.15  # SAPO asymmetric stronger damping for negative updates (A <= 0)
    entropy_mask_quantile: float = 0.80  # 0.80 = update ONLY top-20% high-entropy fork tokens; 0.0 = all
    min_fork_entropy: float = 0.30
    dynamic_sampling: bool = True  # Skip 0/G and G/G zero-variance groups (DAPO)
    auto_curriculum: bool = True  # Escalate difficulty_scale when a task solves G/G repeatedly
    # Rollout & training hyperparameters (Kaggle 2xT4 friendly)
    steps: int = 40
    prompts_per_step: int = 2
    group_size: int = 4  # Total leaves per prompt (flat: 4; tree_fork: 2 stems x 2 forks = 4!)
    tree_fork_alpha: float = 0.5  # Global-vs-sibling blend on post-fork suffix
    max_new_tokens: int = 768
    temperature: float = 0.7
    top_p: float = 0.95
    mode: str = "thinking"  # "thinking" or "non_thinking"
    difficulties: tuple[str, ...] = ("easy", "medium")
    fuzz_seed: int = 1337
    micro_batch_size: int = 1
    ppo_epochs: int = 2  # 2 inner updates per rollout batch exercises Clip-Higher / SAPO trust region!
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False
    log_every: int = 1
    save_every: int = 20
    seed: int = 42
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class AuditConfig:
    banned_domains: tuple[str, ...] = (
        "huggingface.co",
        "hf.co",
        "datasets-server.huggingface.co",
        "paperswithcode.com",
    )
    ngram_overlap_len: int = 10  # 10 consecutive overlapping tokens = leak!
    external_audit_log: str = "runs/external_audit.jsonl"


def _coerce_dataclass(cls: type, raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in valid:
            raise ValueError(f"Unknown config key '{k}' for {cls.__name__}")
        if k == "lora" and isinstance(v, dict):
            v = _coerce_dataclass(LoRAConfig, v)
        elif isinstance(v, list) and k in (
            "hybrid_modes",
            "mode_weights",
            "target_modules",
            "banned_domains",
            "difficulties",
        ):
            v = tuple(v)
        kwargs[k] = v
    return cls(**kwargs)


def load_sft_config(path: str | Path) -> SFTConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _coerce_dataclass(SFTConfig, raw)


def load_rw_opd_config(path: str | Path) -> RWOPDConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _coerce_dataclass(RWOPDConfig, raw)


def load_rlvr_config(path: str | Path) -> RLVRConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _coerce_dataclass(RLVRConfig, raw)
