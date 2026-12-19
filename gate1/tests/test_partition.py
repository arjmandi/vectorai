import numpy as np
import pytest
from grade import weights
from partition import cost, radix, symbols
from partition_score import ceiling


@pytest.mark.parametrize("k", (3, 4, 10, 22, 36, 64))
@pytest.mark.parametrize("n", (0, 1, 63, 64, 65, 5217))
def test_codes(k, n):
    x = np.random.default_rng(k).integers(k, size=n)
    data = radix(x, k)
    assert len(data) == cost(n, k)
    np.testing.assert_array_equal(symbols(data, n, k), x)


def test_partial_word():
    with pytest.raises(ValueError):
        symbols(b"\xff", 1, 22)
    with pytest.raises(ValueError):
        radix([22], 22)


def test_limit_on_superiority():
    d = {"questions": np.full(200, 5), "correct": np.r_[3, np.full(199, 5)]}
    result = ceiling(d, weights(np.zeros(200), 98))
    assert result["mass_without_error_group"] > 0.36
    assert result["perfect_lower_95"] == 0 and result["perfect_lower_adjusted"] == 0
