"""Launch the pretrained 0.8B GGUF runtime through llama.cpp."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

DEFAULT_MODEL_REPO = "ggml-org/Qwen3.5-0.8B-GGUF"
QUANTIZATIONS = ("Q4_0", "Q8_0", "BF16")


def build_command(
    mode: str,
    executable: str,
    model_repo: str = DEFAULT_MODEL_REPO,
    quantization: str = "Q4_0",
    context_size: int = 4096,
    threads: int | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> list[str]:
    """Build a llama.cpp command without executing it."""
    if mode not in {"chat", "server"}:
        raise ValueError("mode must be 'chat' or 'server'")
    if not model_repo.strip() or ":" in model_repo:
        raise ValueError("model_repo must be a Hugging Face repository ID without a quant suffix")
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"quantization must be one of: {', '.join(QUANTIZATIONS)}")
    if context_size < 256:
        raise ValueError("context_size must be at least 256")
    if threads is not None and threads < 1:
        raise ValueError("threads must be a positive integer")
    if mode == "server" and not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if mode == "server" and not host.strip():
        raise ValueError("host must not be empty")

    command = [executable, "-hf", f"{model_repo}:{quantization}", "-c", str(context_size)]
    if threads is not None:
        command.extend(["-t", str(threads)])
    if mode == "chat":
        command.append("-cnv")
    else:
        command.extend(["--host", host, "--port", str(port)])
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Nova AI's pretrained 0.8B GGUF option with llama.cpp."
    )
    parser.add_argument("mode", choices=("chat", "server"))
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--quantization", choices=QUANTIZATIONS, default="Q4_0")
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--binary",
        help="Optional path/name override; defaults to llama-cli or llama-server by mode.",
    )
    args = parser.parse_args(argv)

    binary_name = args.binary or ("llama-cli" if args.mode == "chat" else "llama-server")
    executable = shutil.which(binary_name)
    if executable is None and Path(binary_name).is_file():
        executable = str(Path(binary_name))
    if executable is None:
        parser.error(
            f"{binary_name!r} was not found. Install a recent llama.cpp build "
            "with Qwen3.5 (qwen35) support, then retry."
        )

    try:
        command = build_command(
            mode=args.mode,
            executable=executable,
            model_repo=args.model_repo,
            quantization=args.quantization,
            context_size=args.context_size,
            threads=args.threads,
            host=args.host,
            port=args.port,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print("Launching:", " ".join(command), flush=True)
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as exc:
        parser.error(f"could not launch llama.cpp: {exc}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
