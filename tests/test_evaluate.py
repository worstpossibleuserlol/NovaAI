import math

import pytest

from nova.evaluate import summarize_loss


def test_evaluation_metrics_use_token_weighted_mean():
    result = summarize_loss(12.0, 4)
    assert result["loss"] == 3.0
    assert math.isclose(result["perplexity"], math.exp(3.0))


def test_evaluation_rejects_zero_tokens():
    with pytest.raises(ValueError, match="token_count"):
        summarize_loss(0.0, 0)
