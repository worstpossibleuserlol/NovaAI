"""Convert JSONL text files to packed uint32 token streams."""

from __future__ import annotations

import argparse
import json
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
    if not args.train.is_file():
        parser.error(f"training file does not exist: {args.train}")
    if not args.validation.is_file():
        parser.error(f"validation file does not exist: {args.validation}")
    if args.train.resolve() == args.validation.resolve():
        parser.error("training and validation inputs must be different files.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            f"Tokenizer has {len(tokenizer):,} tokens; model config requires "
            f"{config.vocab_size:,}. Train with the configured vocabulary size."
        )
    for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
        actual_id = getattr(tokenizer, field)
        expected_id = getattr(config, field)
        if actual_id != expected_id:
            raise ValueError(
                f"Tokenizer {field}={actual_id} does not match model config "
                f"{field}={expected_id}."
            )
    args.output.mkdir(parents=True, exist_ok=True)
    train_examples, train_tokens = write_token_file(
        args.train, args.output / "train.bin", tokenizer
    )
    val_examples, val_tokens = write_token_file(
        args.validation, args.output / "validation.bin", tokenizer
    )
    manifest = {
        "format": "Nova packed token dataset",
        "version": 1,
        "dtype": "uint32",
        "byte_order": "little-endian",
        "tokenizer": str(args.tokenizer.resolve()),
        "vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "train": {
            "source": str(args.train.resolve()),
            "examples": train_examples,
            "tokens": train_tokens,
            "file": "train.bin",
            "bytes": (args.output / "train.bin").stat().st_size,
        },
        "validation": {
            "source": str(args.validation.resolve()),
            "examples": val_examples,
            "tokens": val_tokens,
            "file": "validation.bin",
            "bytes": (args.output / "validation.bin").stat().st_size,
        },
    }
    manifest_path = args.output / "dataset_manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(f"Training: {train_examples:,} examples, {train_tokens:,} tokens")
    print(f"Validation: {val_examples:,} examples, {val_tokens:,} tokens")
    print(f"Dataset manifest: {manifest_path}")
    print(f"Binary files: {args.output}")


if __name__ == "__main__":
    main()
