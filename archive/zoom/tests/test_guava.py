import numpy as np

from src.guava import Bursts, consecutive, literal, verify
from src.papaya import allocate


def test_reveals_ties_and_replicas():
    bids = np.array([[3, 5, 1, 0], [3, 1, 1, 1], [4, 2, 9, 8]])
    d = np.array([3, 3, 4])
    copies = np.array([2, 1, 1])
    seq = literal(bids, d, copies, 80)
    assert seq[:6] == [(2, 0, 0), (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0)]
    tab = Bursts.make(bids, d)
    for k in range(14):
        assert tab.expanded(copies, k) == seq[:k]


def test_random_queues():
    rng = np.random.default_rng(692259)
    for n in (1, 2, 13, 35):
        for width in (1, 2, 5, 8):
            cluster = rng.integers(0, 4, n)
            values = rng.normal(size=(n, width + 1, 3))
            bids = rng.integers(-2, 3, (n, width))
            d = rng.integers(0, width + 1, n)
            tab = Bursts.make(bids, d)
            weights = rng.integers(0, 4, (45, 4))
            weights[0] = 0
            amount = weights[:, cluster] @ d
            budget = np.floor(rng.uniform(0, 1.25, len(weights)) * amount).astype(int)
            budget[-1] = amount[-1]
            result, spent = tab.apply(cluster, weights, budget, values)
            np.testing.assert_array_equal(spent, np.minimum(budget, amount))
            verify(bids, d, tab, cluster, weights, budget, values, result, range(len(weights)))


def test_papaya_order():
    rng = np.random.default_rng(8709)
    n = 97
    depth = rng.integers(1, 9, n)
    order = rng.permutation(n)
    tab = Bursts.make(consecutive(order, depth), depth)
    budgets = np.arange(8 * n + 1)
    actual = np.stack([tab.tally(n, b) for b in budgets])
    np.testing.assert_array_equal(actual, allocate(order, depth, budgets))
