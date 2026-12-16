"""Evaluate a trained Nova checkpoint on a separate JSONL dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from .data import iter_jsonl_text
from .runtime import load_runtime


def summarize_loss(total_negative_log_likelihood: float, token_count: int) -> dict[str, float]:
    if token_count <= 0:
        raise ValueError("token_count must be positive.")
    if not math.isfinite(total_negative_log_likelihood) or total_negative_log_likelihood < 0:
        raise ValueError("total_negative_log_likelihood must be finite and non-negative.")
    loss = total_negative_log_likelihood / token_count
    return {"loss": loss, "perplexity": math.exp(min(loss, 20.0))}


@torch.inference_mode()
def evaluate(
    model: Any,
    tokenizer: Any,
    input_path: str | Path,
    *,
    sequence_length: int,
    max_examples: int | None = None,
) -> dict[str, Any]:
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {source}")
    context_limit = int(getattr(model.config, "max_position_embeddings", 4096))
    if sequence_length < 1 or sequence_length > context_limit:
        raise ValueError(f"sequence_length must be between 1 and {context_limit}.")
    if max_examples is not None and max_examples < 1:
        raise ValueError("max_examples must be positive when supplied.")
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an EOS token.")

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    examples = 0
    sequences = 0
    model_device = next(model.parameters()).device
    for text in iter_jsonl_text(source):
        if max_examples is not None and examples >= max_examples:
            break
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            continue
        token_ids.append(tokenizer.eos_token_id)
        examples += 1
        for offset in range(0, len(token_ids) - 1, sequence_length):
            chunk = token_ids[offset : offset + sequence_length + 1]
            if len(chunk) < 2:
                continue
            input_ids = torch.tensor(chunk[:-1], dtype=torch.long, device=model_device)
            labels = torch.tensor(chunk[1:], dtype=torch.long, device=model_device)
            output = model(input_ids=input_ids.unsqueeze(0), labels=labels.unsqueeze(0))
            count = int(labels.numel())
            total_nll += float(output.loss.item()) * count
            total_tokens += count
            sequences += 1

    if total_tokens == 0:
        raise ValueError("No evaluation tokens were produced from the supplied JSONL file.")
    metrics = summarize_loss(total_nll, total_tokens)
    return {
        "model": getattr(model.config, "nova_model_name", "Nova AI"),
        "dataset": str(source.resolve()),
        "examples": examples,
        "sequences": sequences,
        "evaluated_tokens": total_tokens,
        "sequence_length": sequence_length,
        **metrics,
        "note": (
            "Perplexity is comparable only across identical tokenizers "
            "and evaluation protocols."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Nova AI checkpoint.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="Held-out evaluation JSONL file.")
    parser.add_argument("--output", type=Path, help="Optional path for a JSON metrics report.")
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    args = parser.parse_args()
    model, tokenizer, device = load_runtime(args.model, args.device, args.dtype)
    result = evaluate(
        model,
        tokenizer,
        args.input,
        sequence_length=args.sequence_length,
        max_examples=args.max_examples,
    )
    result["device"] = str(device)
    serialized = json.dumps(result, indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(args.output)
        print(f"Saved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
