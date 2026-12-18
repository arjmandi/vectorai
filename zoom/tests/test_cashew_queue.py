import numpy as np
import pytest

from src.cashew_queue import CASES, code, permutation


def test_precommitted_budgets_and_opening_shuffle_identity():
    assert CASES[0] == (1535, 0) and len({code(*p) for p in CASES}) == 8
    for n in (1, 17, 2048):
        assert np.array_equal(permutation(n, 0), np.arange(n))
        assert np.array_equal(permutation(n, 1), np.random.default_rng(910978).permutation(n))
    with pytest.raises(ValueError):
        code(1400, 0)
    with pytest.raises(ValueError):
        permutation(4, 2)
