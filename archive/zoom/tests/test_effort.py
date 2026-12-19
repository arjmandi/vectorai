from itertools import combinations, product

import numpy as np
import pytest

from src.effort import assign, distance


def test_discrete_concavity_and_best_batch():
    rng = np.random.default_rng(815)
    x = np.arange(8)
    for _ in range(15):
        spans = np.sort(rng.integers(8, size=(4, 16, 2)), axis=2)
        w = rng.integers(0, 8, size=(4, 16))
        mask = (spans[:, :, :1] <= x) & (x <= spans[:, :, 1:])
        v = []
        for k in range(1, 6):
            scores = np.stack([(mask[:, :, y].any(2) * w).sum(1) for y in combinations(x, k)])
            v.append(scores.max(0))
        v = np.array(v).T
        assert (np.diff(v, n=2, axis=1) <= 0).all()
        for total in (4, 5, 7, 10, 14, 20):
            k = assign(v, total)
            optimum = max(
                v[np.arange(4), p].sum() for p in product(range(5), repeat=4) if sum(p) + 4 == total
            )
            assert v[np.arange(4), k - 1].sum() == optimum


def test_checks():
    with pytest.raises(ValueError):
        assign([[0, 1, 3]], 2)
    with pytest.raises(ValueError):
        assign([[0, 1, 1]], 4)
    assert np.array_equal(assign(np.zeros((12, 4)), 12), np.ones(12))
    x, n = distance(np.array([[4, 5, 6, 9, 12], [3, 4, 5, 6, 8]]), 3, 3)
    np.testing.assert_array_equal(x, [[4, 9, 12], [3, 6, 4]])
    np.testing.assert_array_equal(n, [0, 1])
