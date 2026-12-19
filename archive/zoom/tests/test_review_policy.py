import numpy as np
import pytest

from src.review_policy import allocate_group
from src.review_spend import DEPTH, prices


@pytest.mark.parametrize("seed", range(80))
def test_wave_intervention(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 33)
    cost = prices(rng.integers(5, 385, size=(n, 96)))
    first = rng.normal(size=cost.shape)
    more = rng.normal(size=cost.shape)
    cap = int(cost[:, -1].sum() // rng.choice([2, 4, 8, 16]))
    p, a, _ = allocate_group(cost, first, cap)
    log = []

    def answer(idx):
        log.extend(idx.tolist())
        return more[idx]

    b, c, stats = allocate_group(cost, first, cap, answer)
    np.testing.assert_array_equal(b, np.minimum(a, 2))
    np.testing.assert_array_equal(p, a)
    np.testing.assert_array_equal(np.flatnonzero(b == 2), log)
    assert np.all(c >= b)
    assert (c[b < 2] == a[b < 2]).all()
    assert stats["tokens"] == cost[np.arange(n), c].sum() <= cap
    assert DEPTH[b].sum() <= stats["pairs"]
    more[b < 2] = np.nan
    updated = allocate_group(cost, first, cap, answer)
    np.testing.assert_array_equal(updated[1], c)
