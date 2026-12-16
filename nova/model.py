"""Build Nova AI from random weights with a Llama-compatible architecture."""

from __future__ import annotations

from transformers import LlamaConfig, LlamaForCausalLM

from .config import NovaConfig


def build_model(config: NovaConfig, *, attention_backend: str = "sdpa") -> LlamaForCausalLM:
    config.validate()
    hf_config = LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        max_position_embeddings=config.max_position_embeddings,
        rope_theta=config.rope_theta,
        rms_norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
        hidden_act=config.hidden_act,
        tie_word_embeddings=config.tie_word_embeddings,
        attention_bias=config.attention_bias,
        mlp_bias=config.mlp_bias,
        attention_dropout=config.attention_dropout,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        pad_token_id=config.pad_token_id,
        use_cache=False,
    )
    hf_config._attn_implementation = attention_backend
    hf_config.nova_model_name = config.model_name
    hf_config.nova_parameter_count = config.parameter_count()

    # Transformers initializes fresh parameters here; no pretrained checkpoint is loaded.
    model = LlamaForCausalLM(hf_config)
    actual = sum(parameter.numel() for parameter in model.parameters())
    expected = config.parameter_count()
    if actual != expected:
        raise RuntimeError(
            f"Config counts {expected:,} parameters, but Transformers instantiated {actual:,}."
        )
    if config.expected_parameters is not None and actual != config.expected_parameters:
        raise RuntimeError(
            f"Expected {config.expected_parameters:,} parameters, instantiated {actual:,}."
        )
    model.config.use_cache = False
    return model
