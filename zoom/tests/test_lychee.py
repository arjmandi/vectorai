from itertools import combinations

import numpy as np

from src.guava import Bursts, literal
from src.lychee import SIZE, bids, opportunity


def test_bundle_bound():
    rng = np.random.default_rng(90081)
    p = rng.dirichlet(np.ones(9), 10)[:, :8]
    j = rng.integers(8, size=len(p))
    u = rng.random(len(p))
    w = rng.integers(1, 12, p.shape)
    first, group = opportunity(p, j, u, w)
    assert SIZE == 12600
    v = p * w
    for i in range(len(j)):
        f = u[i] * v[i, j[i]]
        means = [
            (v[i, list(a)].sum() - f) / m for m in range(1, 9) for a in combinations(range(8), m)
        ]
        np.testing.assert_allclose([first[i], group[i]], [max(means[:8]), max(means)])


def test_offers_stop_without_future_peeks():
    first = np.array([0.5, 0.4, 0.8, 0.2])
    later = np.array(
        [
            [0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0.9, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9],
            [-0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.001, 0.3, 0.2, 0.3, 0.5, 0.6, 0.7],
        ]
    )
    x, d = bids(first, later, 1.0, 0.25)
    np.testing.assert_array_equal(d, [8, 2, 1, 8])
    q = np.ones(4, int)
    assert literal(x, d, q, 4) == [(2, 0, 0), (0, 0, 0), (0, 0, 1), (1, 0, 0)]
    y, short = bids(first, later, 4.0, 0.0)
    np.testing.assert_array_equal(short, [2, 2, 1, 2])
    assert Bursts.make(y, short).expanded(q, 30) == literal(y, short, q, 30)
