import pytest

from nova.train import learning_rate_at


def test_learning_rate_warmup_and_cosine_endpoints():
    assert learning_rate_at(0, 100, 10, 1.0, 0.1) == pytest.approx(0.1)
    assert learning_rate_at(9, 100, 10, 1.0, 0.1) == pytest.approx(1.0)
    assert learning_rate_at(99, 100, 10, 1.0, 0.1) == pytest.approx(0.1)


def test_learning_rate_without_warmup_starts_at_maximum():
    assert learning_rate_at(0, 50, 0, 0.5, 0.05) == pytest.approx(0.5)
