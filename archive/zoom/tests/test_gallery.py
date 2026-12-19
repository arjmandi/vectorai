from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.gallery import Chain, Gallery, charge


def masks(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)


def draw(x):
    return [(v.numerator, v.denominator) for v in x]


def verify(data, fee):
    n = len(data.boundaries) - 1
    c = data.chain(fee)
    s = c.solve()
    grid = sorted(set([Fraction(0)] + [Fraction(int(p), int(q)) for p, q in s.release]))
    prices = draw(
        sorted(
            grid + [(u + v) / 2 for u, v in zip(grid[:-1], grid[1:], strict=True)] + [grid[-1] + 1]
        )
    )
    x = s.view(prices)
    assert np.array_equal(x, c.point(prices))
    assert not np.any(x[:-1] & ~x[1:])
    y = data.expand(x, fee)
    assert not np.any(y[:-1] & ~y[1:])
    assert np.array_equal(charge(data.boundaries, y, fee, True)[2], c.bill(x)[1])
    assert s.work["deletions"] == s.work["insertions"] <= 2 * n
    a = masks(n)
    u = a[:, data.positions] @ data.mass
    cost = charge(data.boundaries, a, fee, True)[2]
    for (p, q), observed in zip(prices, y, strict=True):
        values = p * u - q * cost
        t = a[values == values.max()].any(0)
        assert np.array_equal(t, observed)
    track = s.frontier()
    assert len(track.cost) == len(grid)
    for i, t in enumerate(grid[1:]):
        assert t == Fraction(
            int(track.cost[i + 1] - track.cost[i]), int(track.value[i + 1] - track.value[i])
        )
    interval = np.arange(cost.max() + 2)
    selected, real, upper = track.cap(interval)
    v, k = c.bill(selected)
    assert np.array_equal(real, v)
    assert np.all(k <= interval)
    best = np.zeros(interval[-1] + 1, np.int64)
    np.maximum.at(best, cost, u)
    best = np.maximum.accumulate(best)
    assert np.all(v <= best)
    assert np.all(best <= upper + 1e-10)
    assert np.array_equal(np.round(upper[track.cost]), track.value)


@pytest.mark.parametrize("seed", range(320))
def test_short(seed):
    r = np.random.default_rng(seed)
    n = r.integers(1, 10)
    bounds = np.r_[0, np.cumsum(r.integers(1, 9, n))]
    a = r.permutation(n)[: r.integers(0, n + 1)]
    mass = r.integers(0, 6, len(a))
    verify(Gallery.prepare(bounds, a, mass), int(r.integers(0, 16)))


@pytest.mark.parametrize("weights", list(product(range(3), repeat=4)))
def test_ties(weights):
    for h in (0, 1, 2, 4, 8):
        verify(Gallery.prepare([0, 2, 3, 4, 6], range(4), weights), h)


def test_lost_hard_optimum():
    # The more attractive long paragraph does not fit. The smaller is never
    # a price optimum by itself, even though it is the entire hard solution.
    g = Gallery.prepare([0, 10, 12], [0, 1], [9, 1])
    chain = g.chain(0)
    t = chain.solve().frontier()
    selected, lo, hi = t.cap([2])
    assert not selected.any() and lo[0] == 0 and hi[0] == 1.8
    assert chain.bill([False, True]) == (1, 2)


def test_one_charge_per_run():
    # A previous two-word jump charge is repaid when the bridge opens.
    b = [0, 5, 6, 11]
    x = np.array([[1, 0, 1], [1, 1, 1]])
    assert np.array_equal(charge(b, x, 2)[2], [12, 11])
    assert np.array_equal(charge(b, x, 2, True)[2], [14, 13])


def test_adjacent_prices_that_lose_float_resolution():
    q = 10**16
    c = Chain.load([q, q], [q + 1, q], [0, 0])
    path = c.solve()
    assert 1.0 == (q + 1) / q
    assert np.array_equal(path.view([[1, 1], [q + 1, q]]), [[False, True], [True, True]])
    assert np.array_equal(path.sequence()[0], [1, 0])
    assert np.array_equal(c.point(path.release), path.view(path.release))


def test_long_worst_case():
    m = 10000
    r = np.random.default_rng(128)
    b = r.integers(9999, 10005, size=m)
    b[0] = 0
    c = Chain.load(r.integers(1, 1000, size=m), b + 10005, b)
    path = c.solve()
    assert path.work["deletions"] == path.work["insertions"] == 2 * (m - 1)
    assert np.array_equal(c.point(path.release[::131]), path.view(path.release[::131]))


@pytest.mark.parametrize(
    "args",
    (
        ([-1], [1], [0]),
        ([0], [5], [0]),
        ([1], [10], [2]),
        ([1, 1], [1, 1], [0, 1]),
        ([1, 1], [10, 10], [0, -1]),
        ([1, 1], [1, 1], [0]),
        ([2**60], [1], [0]),
        ([1], [2**61], [0]),
        ([1], [2**63], [0]),
        ([1.2], [1], [0]),
    ),
)
def test_invalid(args):
    with pytest.raises(ValueError):
        Chain.load(*args).solve()


def test_extra_guards():
    g = Gallery.prepare([0, 5, 7], [1], [45])
    with pytest.raises(ValueError):
        Gallery.prepare([0, 1], [0, 0], [1, 2])
    with pytest.raises(ValueError):
        g.chain(-1)
    with pytest.raises(ValueError):
        g.chain(2**61)
    with pytest.raises(ValueError):
        g.chain(0).point([[1, 0]])
    with pytest.raises(ValueError):
        g.chain(0).solve().view([[2.5, 3.0]])
    with pytest.raises(ValueError):
        g.chain(0).solve().frontier().cap([-1])
    with pytest.raises(ValueError):
        charge([0, 5, 6], [False], 1)
    with pytest.raises(ValueError):
        charge([0, 5, 4], [False, False], 1)
    with pytest.raises(ValueError):
        g.expand([False, True], 1)
