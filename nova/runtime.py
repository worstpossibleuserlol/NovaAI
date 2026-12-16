"""Shared model-loading and safe autoregressive generation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(device_name)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Unsupported device: {device_name}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is not available.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is not available.")
    elif device.type == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but Apple Metal is not available.")
    elif device.type != "cpu":
        raise ValueError("device must be auto, cpu, cuda[:index], or mps.")
    return device


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    choices = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if dtype_name == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    if dtype_name not in choices:
        raise ValueError("dtype must be auto, fp32, fp16, or bf16.")
    dtype = choices[dtype_name]
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU inference currently requires fp32; use --dtype fp32 or auto.")
    if device.type == "mps" and dtype == torch.bfloat16:
        raise ValueError("MPS inference does not support Nova's bf16 mode; use fp16 or fp32.")
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not report bf16 support; use fp16 or fp32.")
    return dtype


def load_runtime(model_path: str | Path, device_name: str = "auto", dtype_name: str = "auto"):
    model_dir = Path(model_path)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"No Hugging Face config.json found in: {model_dir}")

    device = _resolve_device(device_name)
    dtype = _resolve_dtype(dtype_name, device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        trust_remote_code=False,
        local_files_only=True,
    )

    configured_vocab = getattr(model.config, "vocab_size", None)
    if configured_vocab is not None and len(tokenizer) != configured_vocab:
        raise ValueError(
            f"Tokenizer has {len(tokenizer):,} tokens, but checkpoint expects "
            f"{configured_vocab:,}."
        )
    if tokenizer.eos_token_id is None:
        raise ValueError("Checkpoint tokenizer must define an EOS token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Checkpoint has no chat template. Rebuild it with Nova's tokenizer.")

    model.to(device)
    model.eval()
    return model, tokenizer, device


def _encode_chat(tokenizer: Any, messages: list[dict[str, str]], device: torch.device):
    token_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if not isinstance(token_ids, torch.Tensor):
        token_ids = torch.tensor(token_ids, dtype=torch.long)
    if token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    return token_ids.to(device)


def _drop_oldest_turn(messages: list[dict[str, str]]) -> bool:
    """Drop the oldest completed user/assistant turn while retaining the system prompt."""
    start = 1 if messages and messages[0].get("role") == "system" else 0
    if start >= len(messages):
        return False
    if (
        start + 1 < len(messages)
        and messages[start].get("role") == "user"
        and messages[start + 1].get("role") == "assistant"
    ):
        del messages[start : start + 2]
    else:
        del messages[start]
    return True


@torch.inference_mode()
def generate_reply(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    messages: list[dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.05,
) -> tuple[str, int, int]:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Checkpoint has no chat template. Rebuild it with Nova's tokenizer.")
    if not messages:
        raise ValueError("At least one chat message is required.")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in {"system", "user", "assistant"}
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(
                "Messages must contain system/user/assistant roles and string content."
            )
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool):
        raise ValueError("max_new_tokens must be an integer.")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")
    if not math.isfinite(float(temperature)) or temperature < 0:
        raise ValueError("temperature must be a finite non-negative number.")
    if not math.isfinite(float(top_p)) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be greater than 0 and at most 1.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer (0 disables top-k sampling).")
    if not math.isfinite(float(repetition_penalty)) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be a finite number greater than 0.")

    context_limit = int(
        getattr(model.config, "max_position_embeddings", 0)
        or getattr(model.config, "n_positions", 0)
        or 4096
    )
    if max_new_tokens >= context_limit:
        raise ValueError(
            f"max_new_tokens ({max_new_tokens}) must be smaller than the "
            f"{context_limit}-token context window."
        )

    # Keep the system message and newest request; trim old completed turns as needed.
    prompt_messages = [dict(message) for message in messages]
    prompt_ids = _encode_chat(tokenizer, prompt_messages, device)
    while prompt_ids.shape[-1] + max_new_tokens > context_limit:
        if not _drop_oldest_turn(prompt_messages):
            raise ValueError(
                "The system prompt and latest message exceed the model context window. "
                "Shorten the latest message or lower max_new_tokens."
            )
        prompt_ids = _encode_chat(tokenizer, prompt_messages, device)

    input_tokens = int(prompt_ids.shape[-1])
    generation_args: dict[str, Any] = {
        "input_ids": prompt_ids,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
        "repetition_penalty": repetition_penalty,
    }
    if temperature == 0:
        generation_args["do_sample"] = False
    else:
        generation_args.update(
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        if top_k > 0:
            generation_args["top_k"] = top_k

    output = model.generate(**generation_args)
    new_tokens = output[0, input_tokens:]
    return (
        tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
        input_tokens,
        int(new_tokens.numel()),
    )
