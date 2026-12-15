from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from src.price_path import LIMIT, SCALE, Inspector, ordered, quantize, theorem_set, winners


def probes(a, c, grid):
    if grid:
        return [Fraction(i, grid) for i in range(grid + 1)]
    points = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(len(a)), 2):
        if c[i] != c[j]:
            t = Fraction(int(a[i]) - int(a[j]), int(c[i]) - int(c[j]))
            if 0 < t < 1:
                points.add(t)
    keys = sorted(points)
    return keys + [(x + y) / 2 for x, y in zip(keys[:-1], keys[1:], strict=True)]


def slow(a, c, k, p):
    return sorted(range(len(a)), key=lambda i: (int(c[i]) * p - int(a[i]), i))[:k]


def brute(a, c, k, grid=0):
    opened = set()
    for p in probes(a, c, grid):
        opened.update(slow(a, c, k, p))
    return sorted(opened)


def test_tie_at_single_unsampled_price():
    # At p=1/3 all three scores tie. No power-of-two grid sees the winner.
    a, c = [1, 0, 2], [3, 0, 6]
    for grid in (1, 2, 4, 8, 64, 1024, 1 << 20):
        assert winners(a, c, 1, grid).tolist() == [1, 2]
    for grid in (0, 3, 150):
        assert winners(a, c, 1, grid).tolist() == [0, 1, 2]
    assert ordered(a, c, 1, Fraction(1, 3)).tolist() == [0]


def test_short_open_interval_with_distinct_crossings():
    # 1/10001 < p < 1/10000. Both boundaries favor a competing source.
    a = [2, 0, 1]
    c = [20001, 0, 10000]
    assert winners(a, c, 1, 65536).tolist() == [0, 1]
    assert winners(a, c, 1).tolist() == [0, 1, 2]
    assert ordered(a, c, 1, Fraction(2, 20001)).tolist() == [2]


def test_all_small_integer_lines():
    for a in product(range(-1, 2), repeat=3):
        for c in product(range(3), repeat=3):
            for k in (1, 2):
                assert winners(a, c, k).tolist() == brute(a, c, k)


@pytest.mark.parametrize("seed", range(140))
def test_exact_path_and_minimum_paid_access(seed):
    r = np.random.default_rng(seed)
    n = r.integers(1, 17)
    k = r.integers(1, n + 1)
    c = r.integers(0, 13, n)
    truth = r.integers(-5, 5, n)
    low = truth - r.integers(0, 5, n)
    high = truth + r.integers(0, 7, n)
    fee = r.integers(1, 50, n)
    grid = 0 if seed % 3 else seed % 10 + 1
    paid = []

    def f(ids):
        assert set(ids).isdisjoint(paid)
        paid.extend(ids)
        return truth[ids]

    a = Inspector(low, high, c, k, grid)
    got = a.finish(f)
    assert got.ids.tolist() == brute(truth, c, k, grid)
    assert sorted(paid) == theorem_set(low, high, truth, c, k, grid).tolist()
    assert a.request().size == 0
    assert a.path is a.finish(f)
    assert a.trace[-1][0] == 0
    assert sum(t[0] for t in a.trace) == len(paid)
    for p in probes(truth, c, grid):
        exp = slow(truth, c, k, p)
        ids, scores = got.open(p)
        assert ids.tolist() == exp
        assert np.array_equal(scores, truth[exp])
        assert got.open(p, 1)[0].tolist() == exp[:1]
    if n <= 6:
        # Keep the actual instance on a proposed paid subset. Every unseen upper endpoint
        # must preserve the scored result for this to be an exact certificate.
        need = set()
        for i in np.flatnonzero(high != low):
            b = truth.copy()
            b[i] = high[i]
            if i in brute(b, c, k, grid):
                need.add(i)
        valid = [
            sum(fee[i] for i in s)
            for m in range(n + 1)
            for s in combinations(range(n), m)
            if need.issubset(s)
        ]
        assert sum(fee[paid]) == min(valid)


@pytest.mark.parametrize("seed", range(35))
def test_extreme_rational_crossings(seed):
    r = np.random.default_rng(seed + 99873)
    n = 21
    c = r.integers(0, LIMIT + 1, n)
    a = r.integers(-LIMIT, LIMIT + 1, n)
    c[0] = LIMIT
    a[0] = LIMIT
    a[1] = -LIMIT
    k = r.integers(1, n + 1)
    assert winners(a, c, k).tolist() == brute(a, c, k)
    for point in (Fraction(500000000003, 900000000007), Fraction(2, LIMIT), Fraction(1, 1)):
        assert ordered(a, c, k, point).tolist() == slow(a, c, k, point)


def test_no_side_effects_or_uncertified_read():
    a = Inspector([-1, -1, 0], [4, 2, 0], [2, 1, 0], 1, grid=1)
    with pytest.raises(ValueError):
        a.supply([0])
    x = a.request()
    assert x.tolist() == [0]
    x[0] = 2
    assert a.request().tolist() == [0]
    for val in ([-2], [5], [1, 1], [], [0.3]):
        with pytest.raises(ValueError):
            a.supply(val)
    p = a.finish(lambda ids: np.array([-1, 1, 0])[ids])
    with pytest.raises(ValueError):
        p.open(Fraction(1, 2))
    with pytest.raises(ValueError):
        p.open(1, 2)
    with pytest.raises(ValueError):
        a.supply([1])
    assert quantize([-1, 0.5, 1.25]).tolist() == [-SCALE, SCALE // 2, SCALE * 5 // 4]
    with pytest.raises(ValueError):
        quantize([np.nan])
    with pytest.raises(ValueError):
        Inspector([2], [1], [0], 1)


@pytest.mark.parametrize(
    "a,c,k,g",
    [
        ([], [], 1, 1),
        ([0], [1], 0, 0),
        ([0], [1], 2, 0),
        ([1, 2], [3], 1, 0),
        ([1], [-1], 1, 0),
        ([1], [0], True, 0),
        ([0.5], [1], 1, 1),
        ([1], [1], 1, -1),
        ([LIMIT + 1], [0], 1, 0),
        ([-LIMIT - 1], [0], 1, 0),
        ([1], [LIMIT + 1], 1, 0),
    ],
)
def test_bad_input(a, c, k, g):
    with pytest.raises(ValueError):
        winners(a, c, k, g)
