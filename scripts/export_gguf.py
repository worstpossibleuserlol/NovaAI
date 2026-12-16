"""Convert a trained Nova Hugging Face checkpoint to GGUF and quantize it."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp.git"
SUPPORTED_QUANTS = {"F16", "Q4_K_M", "Q5_K_M", "Q8_0"}


def run(command: list[str]) -> None:
    print("+", " ".join(str(part) for part in command))
    subprocess.run(command, check=True)


def verify_gguf(path: Path) -> int:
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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_llama_cpp(directory: Path) -> tuple[Path, Path]:
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", LLAMA_CPP_URL, str(directory)])
    converter = directory / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")

    build_dir = directory / "build"
    run(["cmake", "-S", str(directory), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"])
    run([
        "cmake", "--build", str(build_dir), "--config", "Release",
        "--target", "llama-quantize", "--parallel",
    ])
    binary_name = "llama-quantize.exe" if platform.system() == "Windows" else "llama-quantize"
    candidates = [
        build_dir / "bin" / binary_name,
        build_dir / "bin" / "Release" / binary_name,
    ]
    quantizer = next((path for path in candidates if path.is_file()), None)
    if quantizer is None:
        raise FileNotFoundError("llama-quantize binary not found after CMake build.")
    return converter, quantizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained Nova checkpoint to GGUF.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", default=Path("dist"), type=Path)
    parser.add_argument("--llama-cpp", default=Path("vendor/llama.cpp"), type=Path)
    parser.add_argument("--quantization", choices=sorted(SUPPORTED_QUANTS), default="Q4_K_M")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    model_dir = args.model.resolve()
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            "Provide a trained Hugging Face model directory containing config.json."
        )
    if not any(model_dir.glob("*.safetensors")) and not any(model_dir.glob("pytorch_model*.bin")):
        raise FileNotFoundError("No model weight files found in checkpoint directory.")

    llama_dir = args.llama_cpp.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.skip_build:
        converter = llama_dir / "convert_hf_to_gguf.py"
        binary_name = "llama-quantize.exe" if platform.system() == "Windows" else "llama-quantize"
        candidates = [
            llama_dir / "build" / "bin" / binary_name,
            llama_dir / "build" / "bin" / "Release" / binary_name,
        ]
        quantizer = next((path for path in candidates if path.is_file()), None)
        if not converter.is_file() or quantizer is None:
            raise FileNotFoundError("Required llama.cpp converter or quantizer was not found.")
    else:
        converter, quantizer = ensure_llama_cpp(llama_dir)

    f16_file = args.output / "NovaAI-0.8B-F16.gguf"
    run([
        sys.executable, str(converter), str(model_dir),
        "--outfile", str(f16_file), "--outtype", "f16",
    ])
    verify_gguf(f16_file)
    if args.quantization == "F16":
        final_file = f16_file
    else:
        final_file = args.output / f"NovaAI-0.8B-{args.quantization}.gguf"
        run([str(quantizer), str(f16_file), str(final_file), args.quantization])
        verify_gguf(final_file)

    try:
        llama_cpp_commit = subprocess.run(
            ["git", "-C", str(llama_dir), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        llama_cpp_commit = "unknown"

    manifest = {
        "model": "Nova AI 0.8B",
        "checkpoint": str(model_dir),
        "format": "GGUF",
        "quantization": args.quantization,
        "converter": "llama.cpp",
        "llama_cpp_commit": llama_cpp_commit,
        "artifact": {
            "file": final_file.name,
            "bytes": verify_gguf(final_file),
            "sha256": sha256_file(final_file),
        },
    }
    manifest_path = args.output / "NovaAI-0.8B-export.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(f"GGUF export verified: {final_file}")
    print(f"SHA-256: {manifest['artifact']['sha256']}")
    print(f"Export manifest: {manifest_path}")


if __name__ == "__main__":
    main()
