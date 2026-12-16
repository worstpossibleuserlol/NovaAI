"""Shared model-loading and autoregressive generation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_runtime(model_path: str | Path, device_name: str = "auto", dtype_name: str = "auto"):
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    if dtype_name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif device.type == "cuda":
            dtype = torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=False
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def generate_reply(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    messages: list[dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> tuple[str, int, int]:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Checkpoint has no chat template. Rebuild it with Nova's tokenizer.")
    if max_new_tokens < 1 or temperature < 0 or not 0.0 <= top_p <= 1.0:
        raise ValueError("Invalid generation settings.")
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if not isinstance(prompt_ids, torch.Tensor):
        prompt_ids = torch.tensor(prompt_ids, dtype=torch.long)
    prompt_ids = prompt_ids.to(device)
    input_tokens = int(prompt_ids.shape[-1])

    generation_args: dict[str, Any] = {
        "input_ids": prompt_ids,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if temperature == 0:
        generation_args["do_sample"] = False
    else:
        generation_args.update(do_sample=True, temperature=temperature, top_p=top_p)

    output = model.generate(**generation_args)
    new_tokens = output[0, input_tokens:]
    return (
        tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
        input_tokens,
        int(new_tokens.numel()),
    )
