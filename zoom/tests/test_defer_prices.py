from itertools import product

import numpy as np
import pytest

from experiments.defer_prices import cheapest, ideal, verify_lp
from src.guten_price import frontier


@pytest.mark.parametrize("seed", range(4))
def test_best_per_request_and_equal_randomizations(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 4, (6, 4))
    p = rng.integers(0, 25, (6, 4))
    p[:, 0] = 0
    results = ideal(q, p)
    best = np.full(19, 1 << 55, "i8")
    for t in product(range(4), repeat=6):
        loc = (np.arange(6), t)
        points = int(q[loc].sum())
        best[: points + 1] = np.minimum(best[: points + 1], int(p[loc].sum()))
    assert np.array_equal(results, best)
    bound = rng.integers(0, 5, 6)
    cost, a, b, w = cheapest(q, p, bound, 3)
    for i in range(len(cost)):
        if q[i].max() < bound[i]:
            assert np.isnan(cost[i])
            continue
        verify_lp(3 - q[i], -p[i], 3 - bound[i], -cost[i])
        assert (1 - w[i]) * q[i, a[i]] + w[i] * q[i, b[i]] >= bound[i] - 1e-10
    score = frontier(p, q, bound)[0]
    for i, v in enumerate(score):
        verify_lp(p[i], q[i], bound[i], v)
