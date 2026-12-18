"""Dual-mode thinking formatter (thinking / non_thinking / cross_mode) + native parallel tool-calling."""

from __future__ import annotations

import json
import re
from typing import Any

THINK_BLOCK_RE = re.compile(
    r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)\s*",
    flags=re.DOTALL,
)
TOOL_CALLS_RE = re.compile(r"<tool_calls>\s*(.*?)\s*</tool_calls>", flags=re.DOTALL)

VALID_MODES = ("thinking", "non_thinking", "cross_mode")


def strip_thinking(text: str) -> str:
    """Remove any <think>...</think> (Qwen/DeepSeek) or <|channel>thought...<channel|> (Gemma 4) blocks."""
    return THINK_BLOCK_RE.sub("", text).lstrip()


def extract_thinking(text: str) -> tuple[str, str]:
    """Split assistant response into (thinking_text, visible_text) across Qwen and Gemma 4 formats."""
    match = re.search(r"<think>(.*?)</think>\s*(.*)", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    gemma_match = re.search(r"<\|channel>thought\s*(.*?)<channel\|>\s*(.*)", text, flags=re.DOTALL)
    if gemma_match:
        return gemma_match.group(1).strip(), gemma_match.group(2).strip()
    return "", text.strip()


def format_parallel_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    """Serialize one or more parallel tool calls into a canonical JSON block.

    Inspired by DeepSeek V4.1 Flash 1214: batching independent tool calls in a single
    assistant turn dramatically cuts multi-step agent loop overhead.
    """
    normalized = []
    for idx, call in enumerate(tool_calls):
        normalized.append(
            {
                "id": call.get("id", f"call_{idx + 1}"),
                "name": call["name"],
                "arguments": call.get("arguments", {}),
            }
        )
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return f"<tool_calls>\n{payload}\n</tool_calls>"


def parse_parallel_tool_calls(text: str) -> list[dict[str, Any]] | None:
    """Parse <tool_calls>[...]</tool_calls> from model output; returns None if absent or malformed."""
    match = TOOL_CALLS_RE.search(text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list) or not parsed:
        return None
    for item in parsed:
        if not isinstance(item, dict) or "name" not in item:
            return None
        if "arguments" in item and not isinstance(item["arguments"], dict):
            return None
    return parsed


def format_assistant_turn(
    content: str,
    thinking: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
) -> str:
    """Format a single assistant turn with explicit <think>...</think> and optional parallel tool calls."""
    parts: list[str] = []
    if enable_thinking and thinking.strip():
        parts.append(f"<think>\n{thinking.strip()}\n</think>")
    else:
        # Empty <think></think> prefill for fast non-thinking mode
        parts.append("<think></think>")

    body = content.strip()
    if tool_calls:
        tc_block = format_parallel_tool_calls(tool_calls)
        body = f"{body}\n{tc_block}".strip() if body else tc_block
    if body:
        parts.append(body)
    return "\n".join(parts)


def render_prefix(
    messages: list[dict[str, Any]],
    mode: str = "thinking",
) -> str:
    """Render conversation history ending right before an assistant generation turn.

    Modes (from RW-OPD Hybrid-Thinking Mixing):
    - `thinking`: keep historical <think> blocks, prompt assistant with `<think>\n` (`enable_thinking=True`).
    - `non_thinking`: strip historical <think> blocks, prefill `<think></think>\n` (`enable_thinking=False`).
    - `cross_mode`: strip historical <think> blocks from past turns, BUT enable thinking (`<think>\n`)
      for the current turn so the model remains robust on bare contexts without prior reasoning traces!
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'; expected one of {VALID_MODES}")

    keep_history_thinking = mode == "thinking"
    enable_current_thinking = mode in ("thinking", "cross_mode")

    lines: list[str] = []
    for msg in messages:
        role = msg["role"]
        raw_content = msg.get("content", "") or ""
        thinking = msg.get("thinking", "") or ""
        tool_calls = msg.get("tool_calls")

        if role == "assistant":
            if keep_history_thinking:
                if "<think>" in raw_content:
                    rendered = raw_content
                else:
                    rendered = format_assistant_turn(
                        raw_content, thinking=thinking, tool_calls=tool_calls, enable_thinking=True
                    )
            else:
                cleaned = strip_thinking(raw_content)
                if tool_calls and "<tool_calls>" not in cleaned:
                    tc_block = format_parallel_tool_calls(tool_calls)
                    cleaned = f"{cleaned}\n{tc_block}".strip() if cleaned else tc_block
                rendered = cleaned
            lines.append(f"<|im_start|>assistant\n{rendered}<|im_end|>")
        elif role == "tool":
            tool_name = msg.get("name", "tool")
            call_id = msg.get("tool_call_id", "")
            header = f"{tool_name} ({call_id})" if call_id else tool_name
            lines.append(f"<|im_start|>tool\n[{header}]\n{raw_content}<|im_end|>")
        else:
            lines.append(f"<|im_start|>{role}\n{raw_content}<|im_end|>")

    # Open the target assistant turn with the exact mode prefix
    if enable_current_thinking:
        lines.append("<|im_start|>assistant\n<think>\n")
    else:
        lines.append("<|im_start|>assistant\n<think></think>\n")
    return "\n".join(lines)


def render_sft_example(
    messages: list[dict[str, Any]],
    mode: str = "thinking",
) -> tuple[str, str]:
    """Return (prompt_prefix, target_completion) for assistant-only masked SFT."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("SFT example must end with an assistant turn.")

    history = messages[:-1]
    target = messages[-1]
    prompt = render_prefix(history, mode=mode)

    enable_current_thinking = mode in ("thinking", "cross_mode")
    raw_content = target.get("content", "") or ""
    thinking = target.get("thinking", "") or ""
    tool_calls = target.get("tool_calls")

    # If target content already contains <think>...</think>, extract parts cleanly
    if "<think>" in raw_content:
        extracted_think, visible = extract_thinking(raw_content)
        if not thinking:
            thinking = extracted_think
        raw_content = visible

    if tool_calls and "<tool_calls>" not in raw_content:
        tc_block = format_parallel_tool_calls(tool_calls)
        raw_content = f"{raw_content}\n{tc_block}".strip() if raw_content else tc_block

    if enable_current_thinking:
        completion = f"{thinking.strip()}\n</think>\n{raw_content.strip()}<|im_end|>"
    else:
        completion = f"{raw_content.strip()}<|im_end|>"

    return prompt, completion
