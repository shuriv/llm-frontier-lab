"""Data loaders for local synthetic benchmarks, binary token files, and HF streaming (FineWeb-Edu)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .config import DataConfig, ModelConfig


def synthetic_batch_iterator(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Deterministic structured token benchmark testing BOTH local N-gram memory (Engram)
    and multi-hop associative recall (mHC + Looped depth).
    """
    rng = np.random.default_rng(seed)
    # Fixed deterministic bigram/trigram lookup facts so Engram has real learnable static rules
    fact_rng = np.random.default_rng(12345)
    num_facts = min(256, max(16, vocab_size // 4))
    fact_keys_a = fact_rng.integers(4, vocab_size, size=num_facts, dtype=np.int32)
    fact_keys_b = fact_rng.integers(4, vocab_size, size=num_facts, dtype=np.int32)
    fact_vals = fact_rng.integers(4, vocab_size, size=num_facts, dtype=np.int32)

    while True:
        seq = rng.integers(4, vocab_size, size=(batch_size, seq_len + 1), dtype=np.int32)
        # Inject recurring static trigram facts (a, b -> val) and in-context copy segments
        for b in range(batch_size):
            # 1) Static trigram facts every ~16 tokens
            for pos in range(0, seq_len - 3, 16):
                idx = int(rng.integers(0, num_facts))
                seq[b, pos] = fact_keys_a[idx]
                seq[b, pos + 1] = fact_keys_b[idx]
                seq[b, pos + 2] = fact_vals[idx]

            # 2) In-context delayed copy span (tests attention + deep reasoning)
            if seq_len >= 32:
                span = 8
                src = int(rng.integers(2, seq_len // 3))
                dst = int(rng.integers(seq_len // 2, seq_len - span - 1))
                seq[b, dst - 1] = 2  # copy-trigger token
                seq[b, dst : dst + span] = seq[b, src : src + span]

        yield seq[:, :-1], seq[:, 1:]


def bin_file_batch_iterator(
    bin_path: str | Path,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Memory-mapped uint16/int32 flat token array loader (NanoGPT style)."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = len(arr)
    if n <= seq_len + 1:
        raise ValueError(f"Token file {bin_path} is too short ({n} tokens) for seq_len={seq_len}")
    rng = np.random.default_rng(seed)
    while True:
        starts = rng.integers(0, n - seq_len - 1, size=batch_size)
        x = np.stack([arr[s : s + seq_len].astype(np.int32) for s in starts], axis=0)
        y = np.stack([arr[s + 1 : s + 1 + seq_len].astype(np.int32) for s in starts], axis=0)
        yield x, y


def hf_stream_batch_iterator(
    data_cfg: DataConfig,
    batch_size: int,
    seq_len: int,
    split: str = "train",
    seed: int = 42,
    skip_docs: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stream FineWeb-Edu (or any HuggingFace text dataset) packed into exact (B, T) blocks."""
    try:
        import tiktoken
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "hf_stream data source requires `datasets` and `tiktoken`: pip install datasets tiktoken"
        ) from exc

    enc = tiktoken.get_encoding(data_cfg.tokenizer_name)
    eot = enc.eot_token

    ds = load_dataset(
        data_cfg.dataset_name,
        name=data_cfg.dataset_config or None,
        split=split,
        streaming=True,
    )
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)

    buf: list[int] = []
    chunk_tokens = batch_size * (seq_len + 1)

    while True:
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue
            buf.extend(enc.encode_ordinary(text))
            buf.append(eot)

            while len(buf) >= chunk_tokens:
                raw = np.asarray(buf[:chunk_tokens], dtype=np.int32).reshape(batch_size, seq_len + 1)
                del buf[:chunk_tokens]
                yield raw[:, :-1], raw[:, 1:]


def build_data_iterators(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    batch_size: int,
    seed: int,
) -> tuple[Iterator[tuple[np.ndarray, np.ndarray]], Iterator[tuple[np.ndarray, np.ndarray]]]:
    """Create (train_iter, val_iter) with disjoint seeds/slices."""
    if data_cfg.source == "synthetic":
        vocab = min(data_cfg.synthetic_vocab_size, model_cfg.vocab_size)
        train_it = synthetic_batch_iterator(batch_size, model_cfg.max_seq_len, vocab, seed=seed)
        val_it = synthetic_batch_iterator(batch_size, model_cfg.max_seq_len, vocab, seed=seed + 9999)
        return train_it, val_it

    if data_cfg.source == "bin_file":
        train_it = bin_file_batch_iterator(data_cfg.bin_path, batch_size, model_cfg.max_seq_len, seed=seed)
        val_it = bin_file_batch_iterator(data_cfg.bin_path, batch_size, model_cfg.max_seq_len, seed=seed + 9999)
        return train_it, val_it

    if data_cfg.source == "hf_stream":
        # Hold out first 500 shuffled docs strictly for validation, train starts after skip_docs=500
        val_it = hf_stream_batch_iterator(data_cfg, batch_size, model_cfg.max_seq_len, seed=seed + 777, skip_docs=0)
        train_it = hf_stream_batch_iterator(data_cfg, batch_size, model_cfg.max_seq_len, seed=seed, skip_docs=500)
        return train_it, val_it

    raise ValueError(f"Unknown data source: {data_cfg.source}")
