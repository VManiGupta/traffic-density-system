import pytest

from app.density import DensityEstimator


def test_classify_thresholds():
    d = DensityEstimator(window=5, low_max=4, high_min=9)
    assert d.classify(0) == "LOW"
    assert d.classify(4) == "LOW"
    assert d.classify(5) == "MEDIUM"
    assert d.classify(8) == "MEDIUM"
    assert d.classify(9) == "HIGH"
    assert d.classify(100) == "HIGH"


def test_invalid_bounds_auto_fixed():
    d = DensityEstimator(window=5, low_max=10, high_min=3)
    assert d.high_min == d.low_max + 1


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        DensityEstimator(window=0)


def test_window_voting_stabilises_result():
    # One noisy HIGH frame inside mostly LOW traffic must NOT flip the result.
    d = DensityEstimator(window=5, low_max=4, high_min=9)
    result = None
    for count in [1, 1, 10, 1, 1, 2, 1, 1, 1, 1]:
        result = d.update(count)
    assert result == "LOW"


def test_sustained_high_traffic_is_high():
    d = DensityEstimator(window=5, low_max=4, high_min=9)
    result = None
    for _ in range(6):
        result = d.update(12)
    assert result == "HIGH"


def test_fifteen_frame_window_default():
    d = DensityEstimator(low_max=4, high_min=9)
    assert d.window == 15
    # 7 LOW then 8 HIGH inside a 15-frame window -> HIGH wins the majority
    result = None
    for i in range(15):
        result = d.update(1 if i < 7 else 12)
    assert result == "HIGH"


def test_default_thresholds_classify_correctly():
    # config defaults: low_max=8, high_min=18
    d = DensityEstimator()
    assert d.low_max == 8 and d.high_min == 18
    assert d.classify(8) == "LOW"
    assert d.classify(9) == "MEDIUM"
    assert d.classify(18) == "HIGH"


def test_set_window_truncates_history():
    d = DensityEstimator(window=15, low_max=4, high_min=9)
    for _ in range(10):
        d.update(12)  # fill with HIGH
    d.set_window(3)
    result = None
    for _ in range(3):
        result = d.update(1)  # now only LOW votes remain in window
    assert result == "LOW"