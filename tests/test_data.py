import numpy as np
import pytest
import torch

from nova.data import extract_text, get_batch


def test_extract_plain_text():
    assert extract_text({"text": "hello"}) == "hello"


def test_extract_conversation():
    result = extract_text({
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
    })
    assert "<|im_start|>user\nhello<|im_end|>" in result
    assert "<|im_start|>assistant\nhi<|im_end|>" in result


def test_get_batch_shapes_and_shift():
    tokens = np.arange(100, dtype=np.uint32)
    x, y = get_batch(tokens, 4, 8, torch.device("cpu"))
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert torch.all(y[:, :-1] == x[:, 1:])


def test_get_batch_rejects_short_data():
    with pytest.raises(ValueError):
        get_batch(np.arange(8, dtype=np.uint32), 2, 8, torch.device("cpu"))
