import json
import sys
from pathlib import Path

import pytest

from nova import prepare_data

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    bos_token_id = 2
    eos_token_id = 3
    pad_token_id = 0

    def __len__(self):
        return 32768

    def encode(self, text, add_special_tokens=False):
        return [10, 11, 12]


def test_prepare_data_writes_manifest_and_token_streams(tmp_path, monkeypatch):
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    train_path.write_text('{"text":"training sample"}\n', encoding="utf-8")
    validation_path.write_text('{"text":"validation sample"}\n', encoding="utf-8")
    output = tmp_path / "processed"
    monkeypatch.setattr(
        prepare_data.AutoTokenizer, "from_pretrained",
        lambda *args, **kwargs: FakeTokenizer(),
    )
    monkeypatch.setattr(sys, "argv", [
        "nova-prepare-data",
        "--train", str(train_path),
        "--validation", str(validation_path),
        "--tokenizer", str(tmp_path / "tokenizer"),
        "--output", str(output),
        "--config", str(ROOT / "configs" / "nova-0.8b.json"),
    ])

    prepare_data.main()

    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dtype"] == "uint32"
    assert manifest["train"]["examples"] == 1
    assert manifest["validation"]["tokens"] == 4
    assert (output / "train.bin").stat().st_size == 16
    assert (output / "validation.bin").stat().st_size == 16


def test_prepare_data_rejects_same_train_and_validation_file(tmp_path, monkeypatch):
    source = tmp_path / "same.jsonl"
    source.write_text('{"text":"sample"}\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "nova-prepare-data",
        "--train", str(source),
        "--validation", str(source),
        "--tokenizer", str(tmp_path / "tokenizer"),
    ])
    with pytest.raises(SystemExit):
        prepare_data.main()
