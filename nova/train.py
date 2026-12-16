"""Single-process Nova AI pretraining with mixed precision and resumable checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from .config import NovaConfig
from .data import get_batch
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_at(
    step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def estimate_loss(model, tokens, device, batch_size, sequence_length, batches, precision):
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(batches):
        input_ids, labels = get_batch(tokens, batch_size, sequence_length, device)
        with autocast_context(device, precision):
            output = model(input_ids=input_ids, labels=labels)
        losses.append(float(output.loss.item()))
    model.train(was_training)
    return float(np.mean(losses))


def save_training_state(path, model, optimizer, scaler, step, best_val_loss, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config.to_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    torch.save(state, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Nova AI from random initialization.")
    parser.add_argument("--config", default="configs/nova-0.8b.json", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--data", default="data/processed", type=Path)
    parser.add_argument("--out", default="runs/nova-0.8b", type=Path)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    positive_values = [
        args.max_steps, args.batch_size, args.seq_len, args.grad_accum,
        args.eval_every, args.eval_batches, args.save_every, args.log_every,
    ]
    if min(positive_values) < 1:
        parser.error(
            "Step, batch, sequence, accumulation, evaluation, and save intervals must be positive."
        )
    if args.learning_rate <= 0 or args.min_learning_rate < 0:
        parser.error("Learning rates must be non-negative, with learning-rate greater than zero.")
    if args.min_learning_rate > args.learning_rate:
        parser.error("min-learning-rate cannot exceed learning-rate.")
    if args.warmup_steps < 0 or args.grad_clip <= 0:
        parser.error("warmup-steps must be non-negative and grad-clip must be positive.")
    if args.warmup_steps >= args.max_steps:
        parser.error("warmup-steps must be smaller than max-steps.")

    set_seed(args.seed)
    config = NovaConfig.from_json(args.config)
    if args.seq_len > config.max_position_embeddings:
        parser.error("seq-len exceeds the model context window.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = args.precision
    if precision == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            precision = "bf16"
        elif device.type == "cuda":
            precision = "fp16"
        else:
            precision = "fp32"
    if device.type == "cpu" and precision != "fp32":
        print("Warning: CPU training uses fp32; overriding requested mixed precision.")
        precision = "fp32"
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("This CUDA device does not report bfloat16 support; use fp16 or auto.")

    train_path = args.data / "train.bin"
    validation_path = args.data / "validation.bin"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(
            f"Expected {train_path} and {validation_path}; run nova.prepare_data first."
        )
    train_tokens = np.memmap(train_path, dtype="<u4", mode="r")
    validation_tokens = np.memmap(validation_path, dtype="<u4", mode="r")
    required = args.seq_len + 2
    if len(train_tokens) < required or len(validation_tokens) < required:
        raise ValueError(f"Both token files need at least {required} tokens.")

    args.out.mkdir(parents=True, exist_ok=True)
    model = build_model(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Nova model: {parameter_count:,} parameters")
    print(f"Device: {device}; precision: {precision}; sequence length: {args.seq_len}")

    if not args.no_gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.to(device)

    decay_params, no_decay_params = [], []
    for _, parameter in model.named_parameters():
        if parameter.requires_grad:
            (decay_params if parameter.ndim >= 2 else no_decay_params).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and precision == "fp16")
    )

    start_step, best_val_loss = 0, float("inf")
    if args.resume:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        checkpoint_config = checkpoint.get("config")
        if checkpoint_config and checkpoint_config != config.to_dict():
            raise ValueError("Resume checkpoint config differs from the requested model config.")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint["step"])
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        if start_step >= args.max_steps:
            raise ValueError("Resume checkpoint already reached or exceeded --max-steps.")
        if "python_rng" in checkpoint:
            random.setstate(checkpoint["python_rng"])
        if "numpy_rng" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng"])
        if "torch_rng" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and "cuda_rng" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        print(f"Resumed from step {start_step:,}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            f"Tokenizer size {len(tokenizer):,} does not match config {config.vocab_size:,}."
        )
    special_ids = {
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    for field, actual_id in special_ids.items():
        if actual_id != getattr(config, field):
            raise ValueError(
                f"Tokenizer {field}={actual_id} does not match model config "
                f"{field}={getattr(config, field)}."
            )

    def file_identity(path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {
            "path": str(path.resolve()),
            "bytes": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
        }

    tokenizer_files = []
    for tokenizer_file in sorted(path for path in args.tokenizer.rglob("*") if path.is_file()):
        identity = file_identity(tokenizer_file)
        identity["path"] = str(tokenizer_file.relative_to(args.tokenizer))
        tokenizer_files.append(identity)

    run_metadata = {
        "model_config": config.to_dict(),
        "training_arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "data": {
            "train": {**file_identity(train_path), "tokens": int(len(train_tokens))},
            "validation": {
                **file_identity(validation_path), "tokens": int(len(validation_tokens))
            },
        },
        "tokenizer": {
            "path": str(args.tokenizer.resolve()),
            "vocab_size": len(tokenizer),
            "files": tokenizer_files,
        },
    }
    metadata_path = args.out / "run_metadata.json"
    if args.resume and metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        for field in ("model_config", "data", "tokenizer"):
            if previous.get(field) != run_metadata[field]:
                raise ValueError(
                    f"Resume {field} differs from the original run metadata. "
                    "Use the original files or start a new output directory."
                )
        critical_args = (
            "batch_size", "seq_len", "grad_accum", "learning_rate",
            "min_learning_rate", "warmup_steps", "weight_decay", "grad_clip",
            "precision", "seed",
        )
        old_args = previous.get("training_arguments", {})
        changed = [
            name for name in critical_args
            if name in old_args and old_args[name] != run_metadata["training_arguments"][name]
        ]
        if changed:
            raise ValueError(
                "Resume training settings differ from the original run: "
                + ", ".join(changed)
                + ". Start a new output directory to change these settings."
            )
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    metrics_path = args.out / "metrics.jsonl"
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step + 1, args.max_steps + 1):
        lr = learning_rate_at(
            step - 1, args.max_steps, args.warmup_steps,
            args.learning_rate, args.min_learning_rate
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        accumulated_loss = 0.0

        for _ in range(args.grad_accum):
            input_ids, labels = get_batch(train_tokens, args.batch_size, args.seq_len, device)
            with autocast_context(device, precision):
                output = model(input_ids=input_ids, labels=labels)
                loss = output.loss / args.grad_accum
            scaler.scale(loss).backward()
            # loss was divided before backward; sum those micro-batch means once.
            accumulated_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % args.log_every == 0 or step == 1:
            elapsed = max(time.time() - started, 1e-6)
            completed_steps = step - start_step
            tokens_per_second = (
                completed_steps * args.batch_size * args.grad_accum * args.seq_len / elapsed
            )
            print(
                f"step {step:>7,}/{args.max_steps:,} | loss {accumulated_loss:.4f} | "
                f"lr {lr:.3e} | tokens/s {tokens_per_second:.1f}"
            )
            with metrics_path.open("a", encoding="utf-8") as metrics_file:
                metrics_file.write(json.dumps({
                    "step": step, "train_loss": accumulated_loss, "learning_rate": lr,
                    "tokens_per_second": tokens_per_second, "elapsed_seconds": elapsed,
                }) + "\n")

        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = estimate_loss(
                model, validation_tokens, device, args.batch_size,
                args.seq_len, args.eval_batches, precision
            )
            val_perplexity = math.exp(min(val_loss, 20.0))
            print(
                f"validation step {step:,}: loss={val_loss:.4f}, "
                f"perplexity={val_perplexity:.3f}"
            )
            with metrics_path.open("a", encoding="utf-8") as metrics_file:
                metrics_file.write(json.dumps({
                    "step": step, "validation_loss": val_loss,
                    "validation_perplexity": val_perplexity,
                }) + "\n")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_training_state(
                    args.out / "best-training-state.pt",
                    model, optimizer, scaler, step, best_val_loss, config
                )
        if step % args.save_every == 0 or step == args.max_steps:
            save_training_state(
                args.out / "last-training-state.pt",
                model, optimizer, scaler, step, best_val_loss, config
            )

    model.config.use_cache = True
    hf_dir = args.out / "hf"
    hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir, safe_serialization=True)
    tokenizer.save_pretrained(hf_dir)
    print(f"Saved Hugging Face checkpoint and tokenizer to {hf_dir}")
    print("Training complete. Evaluate the checkpoint before describing it as capable.")


if __name__ == "__main__":
    main()
