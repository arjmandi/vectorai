from itertools import product

import numpy as np
import pytest

from src.two_oracle import frontier, policy_rows
from src.two_prefix import optimize


def score(a, b, paid, mask, price, opening):
    return np.prod(np.where(mask, b, a)) - price * (paid[mask].sum() + opening * int(mask.any()))


@pytest.mark.parametrize("seed", range(360))
def test_optimizer(seed):
    r = np.random.default_rng(seed)
    n = 1 + seed % 9
    a, b = r.random((2, n))
    if seed % 3 == 0:
        a[0] = 0.0
    if seed % 7 == 0:
        b[-1] = 0.0
    if seed % 11 == 0:
        a[-1] = b[-1]
    if seed % 13 == 0:
        b[0] = a[0] = 0.0
    price = 0.0 if seed % 17 == 0 else float(10.0 ** r.uniform(-7, 0))
    opening = float(r.integers(10))
    costs = r.integers(1, 21, size=n) + r.random(n)
    pick = optimize(a, b, costs, price, opening)
    masks = np.array(list(product([False, True], repeat=n)))
    values = np.where(masks, b, a).prod(1) - price * (
        (masks * costs).sum(1) + opening * masks.any(1)
    )
    assert np.isclose(
        score(a, b, costs, pick, price, opening), values.max(), rtol=2e-13, atol=2e-15
    )
    if values.max() - values.min() > 1e-14 and (values == values.max()).sum() == 1:
        assert np.array_equal(pick, masks[values.argmax()])


def test_underflow_and_empty():
    assert not optimize([], [], [], 1.0).any()
    assert not optimize([0], [1], [1], 0.5, 1).any()
    assert not optimize([0.75], [0.75], [1], 0.0).any()
    assert optimize([5e-324], [1], [1], 0.1).all()
    assert optimize(np.full(2000, 0.25), np.ones(2000), np.ones(2000), 0.00001).all()
    assert not optimize(np.full(2000, 0.25), np.full(2000, 0.5), np.ones(2000), 0.00001).any()
    assert optimize([0.5], [np.nextafter(0.5, 1.0)], [1], 1e-18).all()


@pytest.mark.parametrize(
    "args",
    [
        ([float("nan")], [0.1], [1], 0.1),
        ([0.8], [1.01], [1], 0.1),
        ([1, 0], [1], [1], 0.0),
        ([1], [1], [0], 1),
        ([0], [0], [1], -0.1),
        ([1], [1], [1], 1, -1),
    ],
)
def test_bad(args):
    with pytest.raises(ValueError):
        optimize(*args)


@pytest.mark.parametrize("seed", range(125))
def test_oracle(seed):
    r = np.random.default_rng(seed)
    k = r.choice([2, 4], size=31)
    x = r.integers(1, 8, (len(k), 4))
    y = r.random((len(k), 16, 2))
    cost, score_table = policy_rows(k, x, y)
    for i, size in enumerate(k):
        for j in (0, 1, 7, 12, 16, 24, 63):
            code = j // 16 if size == 2 else j % 16
            assert cost[i, j] == sum(x[i, h] for h in range(size) if code >> h & 1)
            assert score_table[i, j] == y[i, code, 0]
    c = cost.mean(0)
    v = score_table.mean(0)
    target = min(c) + (max(c) - min(c)) * r.random()
    optimum, i, j, w = frontier(c[None], v[None], np.array([target]), True)
    assert np.allclose((1 - w) * c[i] + w * c[j], target)
    assert np.allclose((1 - w) * v[i] + w * v[j], optimum)
    # A supporting line through a non-vertex mixture majorizes every candidate.
    if c[i[0]] != c[j[0]]:
        slope = (v[j] - v[i]) / (c[j] - c[i])
        assert (v <= optimum + slope * (c - target) + 1e-12).all()
