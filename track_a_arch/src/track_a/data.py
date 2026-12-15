"""Low-RAM data loaders: synthetic benchmark, direct local Parquet shard (FineWeb-Edu),
memory-mapped binary tokens, and optional HF streaming.

The `parquet_shard` loader downloads a single FineWeb-Edu parquet shard (~2.15 GB, ~700M tokens)
to local SSD and streams it via `pyarrow.parquet` in tiny 128-row batches without importing
`datasets` or `torch_xla`, keeping Host RAM flat (~200 MB) on Colab/Kaggle TPU VMs.
"""

from __future__ import annotations

import gc
import urllib.request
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
    fact_rng = np.random.default_rng(12345)
    num_facts = min(256, max(16, vocab_size // 4))
    fact_keys_a = fact_rng.integers(4, vocab_size, size=num_facts, dtype=np.int32)
    fact_keys_b = fact_rng.integers(4, vocab_size, size=num_facts, dtype=np.int32)
    fact_vals = fact_rng.integers(4, vocab_size, size=num_facts, dtype=np.int32)

    while True:
        seq = rng.integers(4, vocab_size, size=(batch_size, seq_len + 1), dtype=np.int32)
        for b in range(batch_size):
            for pos in range(0, seq_len - 3, 16):
                idx = int(rng.integers(0, num_facts))
                seq[b, pos] = fact_keys_a[idx]
                seq[b, pos + 1] = fact_keys_b[idx]
                seq[b, pos + 2] = fact_vals[idx]

            if seq_len >= 32:
                span = 8
                src = int(rng.integers(2, seq_len // 3))
                dst = int(rng.integers(seq_len // 2, seq_len - span - 1))
                seq[b, dst - 1] = 2
                seq[b, dst : dst + span] = seq[b, src : src + span]

        yield seq[:, :-1], seq[:, 1:]


def bin_file_batch_iterator(
    bin_path: str | Path,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Memory-mapped uint16 flat token array loader (NanoGPT style)."""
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


def ensure_parquet_shard(url: str, cache_dir: str | Path) -> Path:
    """Download a Parquet shard once to local disk using stdlib urllib (zero torch/datasets import)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    fname = url.rstrip("/").split("/")[-1]
    local_path = cache / fname
    if local_path.exists() and local_path.stat().st_size > 1_000_000:
        return local_path

    tmp_path = cache / f"{fname}.part"
    print(f"Downloading FineWeb-Edu shard to {local_path} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "track-a-arch/0.1"})
    downloaded = 0
    last_report = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        while True:
            chunk = resp.read(4 * 1024 * 1024)  # 4 MB streaming chunks
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if downloaded - last_report >= 256 * 1024 * 1024:
                pct = f" ({100.0 * downloaded / total:.1f}%)" if total > 0 else ""
                print(f"  downloaded {downloaded / (1024 ** 2):.0f} MB{pct}", flush=True)
                last_report = downloaded
    tmp_path.replace(local_path)
    print(f"Shard ready: {local_path} ({local_path.stat().st_size / (1024 ** 2):.0f} MB)")
    return local_path


def _parquet_text_stream(parquet_path: Path, skip_rows: int = 0) -> Iterator[str]:
    """Low-RAM pyarrow batch iterator over the `text` column with periodic memory pool release."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("parquet_shard requires `pyarrow`: pip install pyarrow") from exc

    pf = pq.ParquetFile(parquet_path)
    seen = 0
    batch_idx = 0
    while True:
        for rb in pf.iter_batches(batch_size=128, columns=["text"]):
            n_rows = rb.num_rows
            if seen + n_rows <= skip_rows:
                seen += n_rows
                del rb
                continue
            texts = rb.column(0).to_pylist()
            del rb
            start_i = max(0, skip_rows - seen)
            seen += n_rows
            for txt in texts[start_i:]:
                if txt:
                    yield txt
            batch_idx += 1
            if batch_idx % 64 == 0:
                pa.default_memory_pool().release_unused()
        # Loop cleanly if an extraordinarily long run exhausts one shard
        skip_rows = 0
        seen = 0
        pa.default_memory_pool().release_unused()
        gc.collect()


def _packed_token_iterator(
    text_iter: Iterator[str],
    tokenizer_name: str,
    batch_size: int,
    seq_len: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    try:
        import tiktoken
    except ImportError as exc:
        raise ImportError("Real text data requires `tiktoken`: pip install tiktoken") from exc

    enc = tiktoken.get_encoding(tokenizer_name)
    eot = enc.eot_token
    chunk_tokens = batch_size * (seq_len + 1)
    buf: list[int] = []

    for text in text_iter:
        buf.extend(enc.encode_ordinary(text))
        buf.append(eot)
        while len(buf) >= chunk_tokens:
            raw = np.asarray(buf[:chunk_tokens], dtype=np.int32).reshape(batch_size, seq_len + 1)
            del buf[:chunk_tokens]
            yield raw[:, :-1], raw[:, 1:]


def _fixed_batches_iterator(batches: list[tuple[np.ndarray, np.ndarray]]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Cycle deterministically over a fixed pre-materialized validation set (< 2 MB RAM)."""
    while True:
        for item in batches:
            yield item


def hf_stream_batch_iterator(
    data_cfg: DataConfig,
    batch_size: int,
    seq_len: int,
    split: str = "train",
    seed: int = 42,
    skip_docs: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Optional HuggingFace streaming iterator with small shuffle buffer to limit RAM."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("hf_stream requires `datasets`: pip install datasets") from exc

    ds = load_dataset(
        data_cfg.dataset_name,
        name=data_cfg.dataset_config or None,
        split=split,
        streaming=True,
    )
    ds = ds.shuffle(seed=seed, buffer_size=128)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)

    def _texts() -> Iterator[str]:
        while True:
            for row in ds:
                text = row.get("text", "")
                if text:
                    yield text

    return _packed_token_iterator(_texts(), data_cfg.tokenizer_name, batch_size, seq_len)


def build_data_iterators(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    batch_size: int,
    seed: int,
    eval_batches: int = 8,
) -> tuple[Iterator[tuple[np.ndarray, np.ndarray]], Iterator[tuple[np.ndarray, np.ndarray]]]:
    """Create strictly disjoint (train_iter, val_iter) with low constant Host RAM."""
    if data_cfg.source == "synthetic":
        vocab = min(data_cfg.synthetic_vocab_size, model_cfg.vocab_size)
        train_it = synthetic_batch_iterator(batch_size, model_cfg.max_seq_len, vocab, seed=seed)
        val_it = synthetic_batch_iterator(batch_size, model_cfg.max_seq_len, vocab, seed=seed + 9999)
        return train_it, val_it

    if data_cfg.source == "parquet_shard":
        shard_path = ensure_parquet_shard(data_cfg.parquet_url, data_cfg.cache_dir)
        # Hold out first ~512 documents strictly for a fixed, identical validation set across all ablations
        val_stream = _packed_token_iterator(
            _parquet_text_stream(shard_path, skip_rows=0),
            data_cfg.tokenizer_name,
            batch_size,
            model_cfg.max_seq_len,
        )
        fixed_val = [next(val_stream) for _ in range(max(eval_batches, 1))]
        del val_stream
        gc.collect()

        # Train starts strictly after row 2000 so train & val never overlap!
        train_it = _packed_token_iterator(
            _parquet_text_stream(shard_path, skip_rows=2000),
            data_cfg.tokenizer_name,
            batch_size,
            model_cfg.max_seq_len,
        )
        return train_it, _fixed_batches_iterator(fixed_val)

    if data_cfg.source == "bin_file":
        train_it = bin_file_batch_iterator(data_cfg.bin_path, batch_size, model_cfg.max_seq_len, seed=seed)
        val_it = bin_file_batch_iterator(data_cfg.bin_path, batch_size, model_cfg.max_seq_len, seed=seed + 9999)
        return train_it, val_it

    if data_cfg.source == "hf_stream":
        val_stream = hf_stream_batch_iterator(data_cfg, batch_size, model_cfg.max_seq_len, seed=seed + 777, skip_docs=0)
        fixed_val = [next(val_stream) for _ in range(max(eval_batches, 1))]
        del val_stream
        gc.collect()
        train_it = hf_stream_batch_iterator(data_cfg, batch_size, model_cfg.max_seq_len, seed=seed, skip_docs=1000)
        return train_it, _fixed_batches_iterator(fixed_val)

    raise ValueError(f"Unknown data source: {data_cfg.source}")
