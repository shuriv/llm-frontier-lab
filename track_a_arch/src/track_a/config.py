"""Configuration dataclasses, YAML loader, and parameter/FLOP accounting."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 50304  # GPT-2 (50257) padded to multiple of 128 for TPU MXU
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    prelude_layers: int = 2
    core_layers: int = 6
    coda_layers: int = 2
    num_loops: int = 1  # 1 = standard Transformer, >1 = Looped Transformer
    mhc_streams: int = 1  # 1 = standard residual, 4 = DeepSeek 4-stream mHC
    mhc_sinkhorn_iters: int = 10
    use_engram: bool = False
    engram_layers: tuple[int, ...] = (1,)  # applied after these prelude layer indices
    engram_ngram_orders: tuple[int, ...] = (2, 3)
    engram_num_heads: int = 4
    engram_head_dim: int = 32
    engram_table_size: int = 65537  # prime table size per (order, head)
    engram_conv_kernel: int = 4
    mtp_steps: int = 0  # 0 = disabled, 1 = ECHO-style next+1 token head
    mtp_loss_weight: float = 0.1
    tie_embeddings: bool = True
    qk_norm: bool = True
    rope_theta: float = 10000.0
    remat: bool = False  # activation checkpointing per block for larger batches/loops
    dtype: str = "bfloat16"

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        return self.d_model // self.n_heads

    @property
    def compute_dtype(self) -> jnp.dtype:
        mapping = {
            "float32": jnp.float32,
            "bfloat16": jnp.bfloat16,
            "float16": jnp.float16,
        }
        if self.dtype not in mapping:
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        return mapping[self.dtype]

    @property
    def unique_layers(self) -> int:
        return self.prelude_layers + self.core_layers + self.coda_layers

    @property
    def effective_depth(self) -> int:
        return self.prelude_layers + self.core_layers * self.num_loops + self.coda_layers

    @property
    def engram_dim(self) -> int:
        return len(self.engram_ngram_orders) * self.engram_num_heads * self.engram_head_dim


@dataclass
class OptimConfig:
    use_muonh: bool = False
    muon_lr: float = 2.0e-2
    adamw_lr: float = 3.0e-3
    engram_lr_mult: float = 5.0  # DeepSeek Engram recipe: higher LR for sparse O(1) lookup tables
    muon_beta: float = 0.95
    muon_ns_steps: int = 5
    muon_nesterov: bool = True
    adamw_b1: float = 0.9
    adamw_b2: float = 0.95
    adamw_eps: float = 1.0e-8
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    warmup_steps: int = 100
    decay_steps: int = 200
    min_lr_ratio: float = 0.1
    decay_type: str = "cosine"  # "cosine" or "linear"


@dataclass
class DataConfig:
    source: str = "synthetic"  # "synthetic", "parquet_shard", "hf_stream", or "bin_file"
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    dataset_config: str = "sample-10BT"
    parquet_url: str = (
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"
    )
    cache_dir: str = "data_cache"
    tokenizer_name: str = "gpt2"
    bin_path: str = ""
    bytes_per_token: float = 4.0  # empirical estimate for BPB
    synthetic_vocab_size: int = 1024


@dataclass
class TrainConfig:
    run_name: str = "toy_run"
    output_dir: str = "runs"
    seed: int = 42
    total_steps: int = 200
    batch_size: int = 8  # global batch size across all devices
    grad_accum_steps: int = 1
    log_every: int = 10
    eval_every: int = 50
    eval_batches: int = 8
    save_every: int = 100


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _coerce_dataclass(cls: type, raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in valid:
            raise ValueError(f"Unknown config key '{k}' for {cls.__name__}")
        if isinstance(v, list) and k in ("engram_layers", "engram_ngram_orders"):
            v = tuple(int(x) for x in v)
        kwargs[k] = v
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ExperimentConfig(
        model=_coerce_dataclass(ModelConfig, raw.get("model")),
        optim=_coerce_dataclass(OptimConfig, raw.get("optim")),
        data=_coerce_dataclass(DataConfig, raw.get("data")),
        train=_coerce_dataclass(TrainConfig, raw.get("train")),
    )


def summarize_params(params: dict[str, Any], cfg: ModelConfig) -> dict[str, int | float]:
    """Break down parameter counts cleanly: active dense backbone vs embeddings vs Engram O(1) tables."""
    active_backbone = 0
    embeddings = 0
    engram_tables = 0
    engram_dense = 0
    mhc_params = 0

    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        keys = [getattr(p, "key", str(p)) for p in path]
        joined = ".".join(str(k) for k in keys)
        n = int(leaf.size)
        if "engram" in joined and "tables" in joined:
            engram_tables += n
        elif "engram" in joined:
            engram_dense += n
            active_backbone += n
        elif "wte" in joined or "lm_head" in joined:
            embeddings += n
        else:
            active_backbone += n
            if "mhc" in joined:
                mhc_params += n

    total = active_backbone + embeddings + engram_tables

    # Approximate active forward+backward FLOPs per token (standard 6 * N_active rule, accounting for loops)
    core_fraction = cfg.core_layers / max(cfg.unique_layers, 1)
    effective_backbone = active_backbone * (1.0 + core_fraction * (cfg.num_loops - 1))
    est_train_flops_per_token = int(6.0 * (effective_backbone + embeddings))

    return {
        "active_backbone_params": active_backbone,
        "embedding_params": embeddings,
        "engram_table_params": engram_tables,
        "engram_dense_params": engram_dense,
        "mhc_params": mhc_params,
        "total_params": total,
        "unique_layers": cfg.unique_layers,
        "effective_depth": cfg.effective_depth,
        "est_train_flops_per_token": est_train_flops_per_token,
    }
