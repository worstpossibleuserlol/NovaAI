from pathlib import Path

import pytest

from scripts.export_gguf import verify_gguf


def test_gguf_magic_is_checked(tmp_path: Path):
    artifact = tmp_path / "sample.gguf"
    artifact.write_bytes(b"GGUF" + b"\x00" * 12)
    assert verify_gguf(artifact) == 16


def test_invalid_gguf_is_rejected(tmp_path: Path):
    artifact = tmp_path / "bad.gguf"
    artifact.write_bytes(b"NOPE")
    with pytest.raises(RuntimeError, match="GGUF magic"):
        verify_gguf(artifact)


def test_missing_gguf_is_rejected(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="not created"):
        verify_gguf(tmp_path / "missing.gguf")
