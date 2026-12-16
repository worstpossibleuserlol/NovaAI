"""Validated configuration and exact parameter accounting for Nova AI."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NovaConfig:
    model_name: str = "NovaAI-0.8B"
    vocab_size: int = 32768
    hidden_size: int = 1536
    intermediate_size: int = 5632
    num_hidden_layers: int = 22
    num_attention_heads: int = 24
    num_key_value_heads: int = 6
    max_position_embeddings: int = 4096
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 2
    eos_token_id: int = 3
    pad_token_id: int = 0
    expected_parameters: int | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "NovaConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("Model config root must be a JSON object.")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Unknown model config key(s): {', '.join(unknown)}")
        return cls(**raw)

    def validate(self) -> None:
        integer_fields = (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
            "bos_token_id", "eos_token_id", "pad_token_id",
        )
        for field_name in integer_fields:
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{field_name} must be an integer.")
        if self.expected_parameters is not None and (
            not isinstance(self.expected_parameters, int)
            or isinstance(self.expected_parameters, bool)
            or self.expected_parameters <= 0
        ):
            raise ValueError("expected_parameters must be a positive integer or null.")
        for field_name in ("tie_word_embeddings", "attention_bias", "mlp_bias"):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be a boolean.")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        float_fields = ("rope_theta", "rms_norm_eps", "initializer_range", "attention_dropout")
        for field_name in float_fields:
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{field_name} must be a finite number.")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be a finite positive number.")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be a finite positive number.")
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be a finite positive number.")
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("attention_dropout must be in the interval [0, 1).")
        if self.hidden_act != "silu":
            raise ValueError("Nova's current Llama architecture requires hidden_act='silu'.")
        if self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be positive.")
        if self.num_hidden_layers <= 0 or self.intermediate_size <= 0:
            raise ValueError("num_hidden_layers and intermediate_size must be positive.")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Attention head counts must be positive.")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")
        if (self.hidden_size // self.num_attention_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension.")
        if self.max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be positive.")
        for token_id in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Special token id {token_id} is outside the vocabulary.")

    def parameter_count(self) -> int:
        """Count bias-free Llama-style GQA + SwiGLU parameters."""
        self.validate()
        width = self.hidden_size
        kv_width = (width // self.num_attention_heads) * self.num_key_value_heads
        embeddings = self.vocab_size * width
        output_head = 0 if self.tie_word_embeddings else embeddings
        attention_per_layer = 2 * width * width + 2 * width * kv_width
        mlp_per_layer = 3 * width * self.intermediate_size
        norms_per_layer = 2 * width
        return (
            embeddings + output_head
            + self.num_hidden_layers * (attention_per_layer + mlp_per_layer + norms_per_layer)
            + width
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a Nova AI model configuration.")
    parser.add_argument("--config", default="configs/nova-0.8b.json")
    args = parser.parse_args()
    config = NovaConfig.from_json(args.config)
    actual = config.parameter_count()
    print(f"Model: {config.model_name}")
    print(f"Parameters: {actual:,} ({actual / 1_000_000_000:.6f}B)")
    if config.expected_parameters is not None and actual != config.expected_parameters:
        raise SystemExit(
            f"Configuration mismatch: expected {config.expected_parameters:,}, got {actual:,}."
        )
    print("Configuration: valid")


if __name__ == "__main__":
    main()
