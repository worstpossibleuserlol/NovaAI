import pytest
import torch

from nova.runtime import _resolve_dtype, generate_reply


class TinyTokenizer:
    chat_template = "test-template"
    eos_token_id = 3
    pad_token_id = 0

    def __init__(self):
        self.last_messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_messages = [dict(message) for message in messages]
        token_count = 1 + sum(max(1, len(message["content"]) // 3) for message in messages)
        return torch.ones((1, token_count), dtype=torch.long)

    def decode(self, token_ids, skip_special_tokens=True):
        return "hello from Nova"


class TinyModel:
    class Config:
        max_position_embeddings = 12

    config = Config()

    def __init__(self):
        self.generation_args = None

    def generate(self, **kwargs):
        self.generation_args = kwargs
        extra = torch.tensor([[7, 8]], device=kwargs["input_ids"].device)
        return torch.cat([kwargs["input_ids"], extra], dim=-1)


def test_generation_trims_old_turns_to_fit_context():
    tokenizer = TinyTokenizer()
    model = TinyModel()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new question"},
    ]
    reply, prompt_tokens, generated = generate_reply(
        model, tokenizer, torch.device("cpu"), messages, max_new_tokens=4
    )
    assert reply == "hello from Nova"
    assert prompt_tokens + 4 <= model.config.max_position_embeddings
    assert tokenizer.last_messages[0]["role"] == "system"
    assert tokenizer.last_messages[-1]["content"] == "new question"
    assert len(tokenizer.last_messages) < len(messages)
    assert generated == 2


def test_generation_rejects_invalid_sampling_settings():
    with pytest.raises(ValueError, match="top_p"):
        generate_reply(
            TinyModel(), TinyTokenizer(), torch.device("cpu"),
            [{"role": "user", "content": "hi"}], top_p=0,
        )


def test_generation_rejects_prompt_that_cannot_fit():
    tokenizer = TinyTokenizer()
    with pytest.raises(ValueError, match="exceed the model context"):
        generate_reply(
            TinyModel(), tokenizer, torch.device("cpu"),
            [{"role": "system", "content": "s" * 100},
             {"role": "user", "content": "u" * 100}],
            max_new_tokens=4,
        )


def test_cpu_dtype_is_safe():
    assert _resolve_dtype("auto", torch.device("cpu")) == torch.float32
    with pytest.raises(ValueError, match="CPU inference"):
        _resolve_dtype("fp16", torch.device("cpu"))
