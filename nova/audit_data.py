"""Audit JSONL corpora for malformed rows, exact duplicates and split leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .data import extract_text


def _digest(text: str) -> str:
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audit_jsonl(path: str | Path, tokenizer: Any | None = None):
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    stats = {
        "path": str(source.resolve()),
        "bytes": source.stat().st_size,
        "lines": 0,
        "blank_lines": 0,
        "invalid_json": 0,
        "non_object_rows": 0,
        "empty_text_rows": 0,
        "usable_rows": 0,
        "unique_rows": 0,
        "duplicate_rows": 0,
        "characters": 0,
        "estimated_tokens": 0 if tokenizer is not None else None,
    }
    digests: set[str] = set()
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stats["lines"] += 1
            if not line.strip():
                stats["blank_lines"] += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid_json"] += 1
                continue
            if not isinstance(record, dict):
                stats["non_object_rows"] += 1
                continue
            text = extract_text(record)
            if not text:
                stats["empty_text_rows"] += 1
                continue
            stats["usable_rows"] += 1
            stats["characters"] += len(text)
            digest = _digest(text)
            if digest in digests:
                stats["duplicate_rows"] += 1
            else:
                digests.add(digest)
                stats["unique_rows"] += 1
            if tokenizer is not None:
                stats["estimated_tokens"] += len(
                    tokenizer.encode(text, add_special_tokens=False)
                )
    stats["duplicate_rate"] = (
        stats["duplicate_rows"] / stats["usable_rows"] if stats["usable_rows"] else 0.0
    )
    stats["invalid_rate"] = (
        (stats["invalid_json"] + stats["non_object_rows"] + stats["empty_text_rows"])
        / stats["lines"]
        if stats["lines"] else 0.0
    )
    return stats, digests


def build_report(train_path, validation_path=None, tokenizer=None):
    train_stats, train_digests = audit_jsonl(train_path, tokenizer)
    datasets = {"train": train_stats}
    overlap = None
    if validation_path is not None:
        validation_stats, validation_digests = audit_jsonl(validation_path, tokenizer)
        datasets["validation"] = validation_stats
        shared = train_digests & validation_digests
        overlap = {
            "shared_unique_documents": len(shared),
            "train_unique_documents": len(train_digests),
            "validation_unique_documents": len(validation_digests),
            "validation_overlap_rate": (
                len(shared) / len(validation_digests) if validation_digests else 0.0
            ),
            "warning": "Review shared documents; overlap can inflate held-out evaluation."
            if shared else None,
        }
    return {
        "format": "Nova AI dataset audit",
        "schema_version": 1,
        "datasets": datasets,
        "train_validation_overlap": overlap,
        "notes": [
            "Duplicate detection normalizes whitespace and is case-sensitive.",
            "The audit does not validate licensing, factuality, privacy or safety.",
            "Token estimates use the supplied tokenizer, when provided.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Nova AI JSONL training datasets.")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-on-invalid", action="store_true")
    parser.add_argument("--fail-on-duplicates", action="store_true")
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    report = build_report(args.train, args.validation, tokenizer)
    serialized = json.dumps(report, indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(args.output)
        print(f"Saved dataset audit to {args.output}")

    invalid = sum(
        stats["invalid_json"] + stats["non_object_rows"] + stats["empty_text_rows"]
        for stats in report["datasets"].values()
    )
    duplicates = sum(stats["duplicate_rows"] for stats in report["datasets"].values())
    overlap = report["train_validation_overlap"]
    shared = overlap["shared_unique_documents"] if overlap else 0
    if args.fail_on_invalid and invalid:
        raise SystemExit(f"Dataset audit failed: found {invalid} invalid or empty rows.")
    if args.fail_on_duplicates and (duplicates or shared):
        raise SystemExit("Dataset audit failed: found duplicates or train/validation overlap.")


if __name__ == "__main__":
    main()
