from pathlib import Path

from nova.config import NovaConfig

ROOT = Path(__file__).resolve().parents[1]


def test_official_config_has_expected_parameter_count():
    config = NovaConfig.from_json(ROOT / "configs" / "nova-0.8b.json")
    assert config.parameter_count() == 801_443_328
    assert config.parameter_count() == config.expected_parameters


def test_gqa_dimensions_are_valid():
    config = NovaConfig.from_json(ROOT / "configs" / "nova-0.8b.json")
    assert config.num_attention_heads % config.num_key_value_heads == 0


def test_tied_embeddings_are_counted_once():
    config = NovaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, tie_word_embeddings=True,
    )
    tied = config.parameter_count()
    untied = NovaConfig(
        **{**config.to_dict(), "tie_word_embeddings": False}
    ).parameter_count()
    assert untied - tied == 128 * 64
