from itertools import permutations, product

import numpy as np
import pytest

from src.cedar_shuffle import moments, redistribute


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_moments(n):
    rng = np.random.default_rng(42)
    x = rng.integers(30, size=(2, n, 3, 2))
    counts = rng.integers(3, size=(2, n))
    a, v = moments(x, counts)
    rows = []
    for k in product(*(permutations(c) for c in counts)):
        q = np.array(k)
        rows.append(x[np.arange(len(k))[:, None], np.arange(n)[None, :], q].sum((0, 1)))
    rows = np.asarray(rows)
    assert np.allclose(rows.mean(0), a.sum(0))
    assert np.allclose(np.cov(rows.T, bias=True), v.sum(0))
    y = redistribute(x, counts, 201248, 143, 17)
    assert np.array_equal(y, redistribute(x, counts, 201248, 143, 64))
    assert set(map(tuple, y)) <= set(map(tuple, rows))


def test_deterministic_when_every_budget_is_the_same():
    x = np.arange(96).reshape(2, 8, 3, 2)
    counts = np.ones((2, 8), int)
    a, v = moments(x, counts)
    assert not v.any()
    assert np.all(a.sum(0) == redistribute(x, counts, 7, 100))
    with pytest.raises(ValueError):
        moments(x, counts * -1)
    with pytest.raises(ValueError):
        redistribute(x, counts * 3, 0, 20)
