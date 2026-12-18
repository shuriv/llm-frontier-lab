"""Universal HuggingFace loader supporting both classic CausalLMs and 2026 multimodal hybrids.

Handles:
  - Native multimodal early-fusion models (`Qwen3.5`, `Qwen4`, `Gemma 4` -> `AutoModelForImageTextToText`)
  - Pure text CausalLMs (`Qwen3`, `SmolLM3`, `Phi-4` -> `AutoModelForCausalLM`)
  - Optional 4-bit NF4 quantization (bitsandbytes) for Kaggle 2xT4 low-VRAM runs.
"""

from __future__ import annotations

from typing import Any

import torch


def load_hf_tokenizer(model_name: str, trust_remote_code: bool = False) -> Any:
    """Load tokenizer directly, falling back to AutoProcessor.tokenizer for VLM checkpoints."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    except Exception:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        tok = getattr(proc, "tokenizer", proc)

    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def _is_multimodal_conditional_gen(config: Any) -> bool:
    model_type = str(getattr(config, "model_type", "")).lower()
    archs = [str(a) for a in (getattr(config, "architectures", None) or [])]
    if any("ConditionalGeneration" in a for a in archs):
        return True
    if model_type.startswith(("qwen3_5", "qwen4", "gemma4")) and hasattr(config, "vision_config"):
        return True
    return False


def load_hf_model(
    model_name: str,
    *,
    load_in_4bit: bool = False,
    fp16: bool = True,
    bf16: bool = False,
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> Any:
    """Load any 2025-2026 HF model cleanly (CausalLM or early-fusion ImageTextToText)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)
    kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }

    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        kwargs["torch_dtype"] = dtype

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if _is_multimodal_conditional_gen(cfg):
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
        except Exception:
            pass

    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
