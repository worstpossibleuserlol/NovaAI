"""Convert JSONL text files to packed uint32 token streams."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from .config import NovaConfig
from .data import write_token_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Nova AI pretraining data.")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/processed"), type=Path)
    parser.add_argument("--config", default=Path("configs/nova-0.8b.json"), type=Path)
    args = parser.parse_args()

    config = NovaConfig.from_json(args.config)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            f"Tokenizer has {len(tokenizer):,} tokens; model config requires "
            f"{config.vocab_size:,}. Train with the configured vocabulary size."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    train_examples, train_tokens = write_token_file(
        args.train, args.output / "train.bin", tokenizer
    )
    val_examples, val_tokens = write_token_file(
        args.validation, args.output / "validation.bin", tokenizer
    )
    print(f"Training: {train_examples:,} examples, {train_tokens:,} tokens")
    print(f"Validation: {val_examples:,} examples, {val_tokens:,} tokens")
    print(f"Binary files: {args.output}")


if __name__ == "__main__":
    main()
