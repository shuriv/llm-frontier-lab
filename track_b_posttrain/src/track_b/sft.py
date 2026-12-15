"""Assistant-only masked SFT trainer with LoRA / optional 4-bit QLoRA (Kaggle 2xT4 & RTX 3050m ready)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import LoRAConfig, SFTConfig, load_sft_config
from .formatting import render_sft_example


class MaskedSFTDataset(Dataset):
    """Tokenizes (prompt_prefix, target_completion) and masks all prompt tokens with -100."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_seq_len: int = 2048,
    ):
        self.samples: list[dict[str, list[int]]] = []
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        for rec in records:
            mode = rec.get("mode", "thinking")
            prompt, completion = render_sft_example(rec["messages"], mode=mode)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            comp_ids = tokenizer.encode(completion, add_special_tokens=False)

            # Keep full completion if possible, left-truncate prompt if exceeding max_seq_len
            max_prompt = max(1, max_seq_len - len(comp_ids))
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:]
            full_ids = (prompt_ids + comp_ids)[:max_seq_len]
            labels = ([-100] * len(prompt_ids) + comp_ids)[:max_seq_len]

            if any(lbl != -100 for lbl in labels):
                self.samples.append(
                    {
                        "input_ids": full_ids,
                        "labels": labels,
                        "pad_id": int(pad_id if pad_id is not None else 0),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_sft_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    pad_id = batch[0]["pad_id"]
    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        n = len(item["input_ids"])
        pad = max_len - n
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        attention_mask.append([1] * n + [0] * pad)
        labels.append(item["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def compute_masked_sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard causal LM cross-entropy strictly over assistant completion tokens (labels != -100)."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def load_hf_model_with_optional_lora(
    model_name: str,
    lora_cfg: LoRAConfig,
    fp16: bool = True,
    bf16: bool = False,
    gradient_checkpointing: bool = True,
):
    """Load HuggingFace CausalLM + tokenizer with optional 4-bit QLoRA & PEFT adapters."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "device_map": "auto"}

    if lora_cfg.enabled and lora_cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if lora_cfg.enabled:
        from peft import LoraConfig as PeftLoraConfig, get_peft_model, prepare_model_for_kbit_training

        if lora_cfg.load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        peft_cfg = PeftLoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.alpha,
            lora_dropout=lora_cfg.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(lora_cfg.target_modules),
        )
        model = get_peft_model(model, peft_cfg)

    return model, tokenizer


def run_sft_training(cfg: SFTConfig) -> dict[str, Any]:
    """Run masked SFT training from a JSONL file of multi-turn trajectories."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    records: list[dict[str, Any]] = []
    with open(cfg.train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    model, tokenizer = load_hf_model_with_optional_lora(
        cfg.student_model,
        cfg.lora,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        bf16=cfg.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    dataset = MaskedSFTDataset(records, tokenizer, max_seq_len=cfg.max_seq_len)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_sft_batch)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    total_opt_steps = min(cfg.max_steps, max(1, (len(loader) * cfg.epochs) // max(cfg.grad_accum_steps, 1)))
    warmup_steps = max(1, int(total_opt_steps * cfg.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    device = next(model.parameters()).device

    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "sft_metrics.jsonl"

    model.train()
    opt_step = 0
    accum_loss = 0.0
    micro_count = 0
    optimizer.zero_grad(set_to_none=True)

    with open(log_path, "w", encoding="utf-8") as log_f:
        for _epoch in range(cfg.epochs):
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_masked_sft_loss(out.logits, labels) / cfg.grad_accum_steps
                loss.backward()
                accum_loss += float(loss.detach().cpu())
                micro_count += 1

                if micro_count >= cfg.grad_accum_steps:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                    if opt_step == 1 or opt_step % cfg.log_every == 0 or opt_step >= total_opt_steps:
                        rec = {
                            "step": opt_step,
                            "sft_loss": accum_loss,
                            "grad_norm": grad_norm,
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                        print(f"[SFT step {opt_step:4d}/{total_opt_steps}] loss={accum_loss:.4f} gnorm={grad_norm:.3f}")

                    if cfg.save_every > 0 and opt_step % cfg.save_every == 0:
                        ckpt_dir = run_dir / f"ckpt_step_{opt_step}"
                        model.save_pretrained(ckpt_dir)
                        tokenizer.save_pretrained(ckpt_dir)

                    accum_loss = 0.0
                    micro_count = 0
                    if opt_step >= total_opt_steps:
                        break
            if opt_step >= total_opt_steps:
                break

    final_dir = run_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    return {"run_name": cfg.run_name, "steps": opt_step, "checkpoint_dir": str(final_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run masked dual-mode SFT.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_sft_config(args.config)
    run_sft_training(cfg)


if __name__ == "__main__":
    main()
