import numpy as np
import pytest

from experiments.price_timing import interval


def test_time_is_ratio_of_totals():
    t = interval([1, 99], [5, 95], "factor", reps=500)
    assert t["value"] == 1
    assert t["lo"] == 95 / 99
    assert t["hi"] == 5


def test_cluster_is_paired():
    x = np.arange(1, 21)
    a = interval(x, 2 * x, "factor")
    b = interval(x + 1, x, "difference")
    for result, target in [(a, 2), (b, 1)]:
        assert result["books"] == 20
        assert all(result[k] == target for k in ("value", "lo", "hi"))


@pytest.mark.parametrize(
    "x,y,kind",
    [
        ([], [], "factor"),
        ([1], [1, 2], "difference"),
        ([1], [np.nan], "difference"),
        ([np.inf], [1], "factor"),
        ([0], [1], "factor"),
        ([1], [1], "compare"),
    ],
)
def test_invalid(x, y, kind):
    with pytest.raises(ValueError):
        interval(x, y, kind)
