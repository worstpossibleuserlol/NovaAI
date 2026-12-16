"""JSONL ingestion and random token-window sampling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch


def _content_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        return "\n".join(part for part in chunks if part.strip()).strip()
    return ""


def extract_text(record: dict[str, Any]) -> str:
    """Accept plain text, prompt/completion, and common chat JSONL schemas."""
    if isinstance(record.get("text"), str):
        return record["text"].strip()
    if "prompt" in record or "completion" in record:
        prompt = _content_to_text(record.get("prompt", ""))
        completion = _content_to_text(record.get("completion", ""))
        combined = "\n".join(part for part in (prompt, completion) if part)
        if combined:
            return combined
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list):
        parts: list[str] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role") or message.get("from") or message.get("speaker") or "user"
            content = _content_to_text(
                message.get("content", message.get("value", message.get("text", "")))
            )
            if content:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(parts).strip()
    return ""


def iter_jsonl_text(path: str | Path) -> Iterator[str]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: skipping invalid JSON at {source}:{line_number}")
                continue
            if isinstance(record, dict):
                text = extract_text(record)
                if text:
                    yield text


def write_token_file(
    source_path: str | Path, destination_path: str | Path, tokenizer: Any
) -> tuple[int, int]:
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define an EOS token.")
    examples = 0
    tokens_written = 0
    with destination.open("wb") as handle:
        for text in iter_jsonl_text(source_path):
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if not token_ids:
                continue
            token_ids.append(eos_id)
            np.asarray(token_ids, dtype="<u4").tofile(handle)
            examples += 1
            tokens_written += len(token_ids)
    if examples == 0 or tokens_written < 2:
        destination.unlink(missing_ok=True)
        raise ValueError(f"No usable training text was found in {source_path}.")
    return examples, tokens_written


def get_batch(
    tokens: np.ndarray, batch_size: int, sequence_length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.ndim != 1:
        raise ValueError("Token array must be one-dimensional.")
    if batch_size <= 0 or sequence_length <= 0:
        raise ValueError("batch_size and sequence_length must be positive.")
    max_start = len(tokens) - sequence_length - 1
    if max_start < 1:
        raise ValueError(
            f"Dataset has {len(tokens)} tokens; at least {sequence_length + 2} are required."
        )
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    x = np.stack([tokens[start : start + sequence_length] for start in starts])
    y = np.stack([tokens[start + 1 : start + sequence_length + 1] for start in starts])
    return (
        torch.from_numpy(x.astype(np.int64, copy=False)).to(device),
        torch.from_numpy(y.astype(np.int64, copy=False)).to(device),
    )
