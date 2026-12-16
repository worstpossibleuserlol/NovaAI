"""Validation and checksum utilities for GGUF artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path


def verify_gguf(path: Path) -> int:
    """Check that a generated artifact exists and starts with the GGUF magic bytes."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected GGUF output was not created: {path}")
    size = path.stat().st_size
    if size < 4:
        raise RuntimeError(f"GGUF output is empty or truncated: {path}")
    with path.open("rb") as handle:
        magic = handle.read(4)
    if magic != b"GGUF":
        raise RuntimeError(f"Output does not have GGUF magic bytes: {path}")
    return size


def sha256_file(path: Path) -> str:
    """Compute SHA-256 incrementally without loading the whole artifact into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
