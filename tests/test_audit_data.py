import json

import pytest

from nova.audit_data import build_report


def test_audit_counts_invalid_empty_duplicates_and_overlap(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(
        "\n".join([
            json.dumps({"text": "same text"}),
            json.dumps({"text": "  same   text  "}),
            "{bad json",
            json.dumps(["not", "an", "object"]),
            json.dumps({"text": "   "}),
            "",
        ]) + "\n",
        encoding="utf-8",
    )
    validation.write_text(
        "\n".join([
            json.dumps({"text": "same text"}),
            json.dumps({"text": "validation only"}),
        ]) + "\n",
        encoding="utf-8",
    )
    report = build_report(train, validation)
    train_stats = report["datasets"]["train"]
    assert train_stats["lines"] == 6
    assert train_stats["blank_lines"] == 1
    assert train_stats["invalid_json"] == 1
    assert train_stats["non_object_rows"] == 1
    assert train_stats["empty_text_rows"] == 1
    assert train_stats["usable_rows"] == 2
    assert train_stats["duplicate_rows"] == 1
    assert report["train_validation_overlap"]["shared_unique_documents"] == 1


def test_audit_requires_existing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        build_report(tmp_path / "missing.jsonl")
