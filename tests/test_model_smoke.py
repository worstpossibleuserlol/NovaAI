import pytest
import torch

from nova.config import NovaConfig
from nova.model import build_model


def test_tiny_model_forward_and_loss():
    pytest.importorskip("transformers")
    config = NovaConfig(
        model_name="NovaAI-test", vocab_size=128, hidden_size=64,
        intermediate_size=160, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=32,
        bos_token_id=2, eos_token_id=3, pad_token_id=0,
    )
    model = build_model(config, attention_backend="eager")
    tokens = torch.randint(0, config.vocab_size, (2, 16))
    output = model(input_ids=tokens, labels=tokens)
    assert output.logits.shape == (2, 16, config.vocab_size)
    assert output.loss is not None
    output.loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
