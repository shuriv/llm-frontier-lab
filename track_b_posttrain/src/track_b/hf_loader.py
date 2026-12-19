"""Universal HuggingFace loader supporting 2026 multimodal hybrids and classic CausalLMs.

Handles:
  - Google Gemma 4 (`google/gemma-4-E2B-it`, `E4B-it`) via `AutoModelForMultimodalLM` /
    `AutoModelForImageTextToText`, with automatic T4 (`sm_75`) fp16 NaN-overflow protection
    (uses 4-bit NF4 + float32 compute when bf16 is unavailable on GPU).
  - Alibaba Qwen3.5 / Qwen4 (`AutoModelForImageTextToText` / `AutoModelForCausalLM`).
  - Pure text CausalLMs (`Qwen3`, `SmolLM3`, `Phi-4`).
"""

from __future__ import annotations

import os
from typing import Any

import torch


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _needs_remote_code(model_name: str, trust_remote_code: bool) -> bool:
    return bool(trust_remote_code or "lfm3" in model_name.lower() or "liquidai/" in model_name.lower())


def load_hf_tokenizer(model_name: str, trust_remote_code: bool = False) -> Any:
    """Load tokenizer directly, falling back to AutoProcessor.tokenizer for VLM/multimodal models."""
    from transformers import AutoTokenizer

    token = _hf_token()
    trc = _needs_remote_code(model_name, trust_remote_code)
    try:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trc, token=token)
    except Exception:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(model_name, trust_remote_code=trc, token=token)
        tok = getattr(proc, "tokenizer", proc)

    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def _is_multimodal_model(config: Any) -> bool:
    model_type = str(getattr(config, "model_type", "")).lower()
    archs = [str(a) for a in (getattr(config, "architectures", None) or [])]
    if any(("ConditionalGeneration" in a or "MultimodalLM" in a) for a in archs):
        return True
    if model_type.startswith(("qwen3_5", "qwen4", "gemma4")) and (
        hasattr(config, "vision_config") or hasattr(config, "audio_config")
    ):
        return True
    return False


def _is_gemma4(config: Any, model_name: str) -> bool:
    model_type = str(getattr(config, "model_type", "")).lower()
    return model_type.startswith("gemma4") or "gemma-4" in model_name.lower() or "gemma4" in model_name.lower()


def _has_native_bf16() -> bool:
    """Return True ONLY for GPUs with hardware native bf16 Tensor Cores (Ampere sm_80+).

    PyTorch 2.x's `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`,
    which misleadingly returns True on Tesla T4 (sm_75) and triggers 3x slower emulated bf16!
    """
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 8


def resolve_safe_precision(
    config: Any,
    model_name: str,
    *,
    load_in_4bit: bool,
    fp16: bool,
    bf16: bool,
    cuda_available: bool | None = None,
    bf16_supported: bool | None = None,
) -> tuple[bool, torch.dtype]:
    """Select numerically safe (load_in_4bit, compute_dtype) — prevents Gemma 4 fp16 NaN & slow T4 bf16 emulation.

    Gemma 4 uses -1e9 attention sentinels, large vision std_bias (~5.4e4), and Per-Layer Embeddings (PLE)
    that overflow float16 (max 65,504) on Turing/T4 GPUs lacking native bf16. On such GPUs we enforce
    4-bit NF4 storage with float32 compute (fits E2B/E4B in ~4-6 GB VRAM with zero fp16 overflow).
    """
    has_cuda = torch.cuda.is_available() if cuda_available is None else cuda_available
    has_bf16 = _has_native_bf16() if bf16_supported is None else bf16_supported

    if _is_gemma4(config, model_name):
        if has_cuda and has_bf16:
            return load_in_4bit, torch.bfloat16
        if has_cuda and not has_bf16:
            # T4 (sm_75) guard: never run Gemma 4 in raw fp16!
            return True, torch.float32
        return False, torch.float32

    if bf16 and (not has_cuda or has_bf16):
        return load_in_4bit, torch.bfloat16
    if fp16 and has_cuda:
        return load_in_4bit, torch.float16
    return load_in_4bit and has_cuda, torch.float32


def load_hf_model(
    model_name: str,
    *,
    load_in_4bit: bool = False,
    fp16: bool = True,
    bf16: bool = False,
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> Any:
    """Load any 2025-2026 HF model cleanly (Gemma 4, Qwen3.5, LFM3, Qwen4, Qwen3, SmolLM3, Phi-4)."""
    # Disable unstable Hub kernel auto-patching on T4 / transformers 5.x (fixes LFM3 mamba-ssm signature crash)
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    token = _hf_token()
    trc = _needs_remote_code(model_name, trust_remote_code)
    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trc, token=token)
    eff_4bit, dtype = resolve_safe_precision(
        cfg, model_name, load_in_4bit=load_in_4bit, fp16=fp16, bf16=bf16
    )

    kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": trc,
        "token": token,
    }
    if eff_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        kwargs["dtype"] = dtype

    def _from_pretrained_safe(cls: Any) -> Any:
        try:
            return cls.from_pretrained(model_name, use_kernels=False, **kwargs)
        except TypeError:
            # Backward-compatible fallback for transformers <5 or classes rejecting use_kernels/dtype
            fb = dict(kwargs)
            if "dtype" in fb:
                fb["torch_dtype"] = fb.pop("dtype")
            return cls.from_pretrained(model_name, **fb)

    if _is_multimodal_model(cfg):
        for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                try:
                    return _from_pretrained_safe(cls)
                except Exception:
                    continue

    return _from_pretrained_safe(AutoModelForCausalLM)
