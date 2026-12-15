from itertools import product

import numpy as np
import pytest

from src.allotment import invoice
from src.mandatory import assign, opening


@pytest.mark.parametrize("seed", range(140))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n, k = rng.integers(1, 6, 2)
    a = rng.integers(1, 19, (n, k))
    cap = 4 * int(n)
    limit = int(rng.integers(3, 20))
    pick = assign(a, cap, limit)
    pool = [
        row
        for row in product(range(k), repeat=n)
        if a[np.arange(n), row].sum() <= cap and a[np.arange(n), row].max() <= limit
    ]
    if not pool:
        assert pick is None
        return

    def changes(v):
        return np.count_nonzero(v), sum(v)

    assert changes(pick) == min(map(changes, pool))
    perm, d = opening(a, rng.random(a.shape).cumsum(1), [4, 8, 16], limit)
    np.testing.assert_array_equal(perm[:, 0], pick)
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(k), perm.shape))
    fee = np.take_along_axis(a, perm, axis=1)
    assert (invoice(d, fee) <= limit).all()
    assert d.min() >= 1 and (np.diff(d, axis=1) >= 0).all()


def test_rejection():
    with pytest.raises(ValueError):
        assign(np.array([[0, 1]]), 3, 5)
    with pytest.raises(ValueError):
        opening(np.array([[3, 4], [5, 4]]), np.ones((2, 2)), [1])
