"""Print the Nova AI model size and architecture summary."""

from __future__ import annotations

import argparse

from nova.config import NovaConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nova-0.8b.json")
    args = parser.parse_args()
    config = NovaConfig.from_json(args.config)
    count = config.parameter_count()
    print(f"{config.model_name}: {count:,} parameters ({count / 1e9:.3f}B)")
    print(
        f"layers={config.num_hidden_layers}, hidden={config.hidden_size}, "
        f"heads={config.num_attention_heads}, kv_heads={config.num_key_value_heads}, "
        f"vocab={config.vocab_size}, context={config.max_position_embeddings}"
    )
    if config.expected_parameters is not None and count != config.expected_parameters:
        raise SystemExit("Parameter count does not match expected_parameters.")


if __name__ == "__main__":
    main()
