from itertools import combinations
from math import comb

import numpy as np
import pytest

from src.sequoia import Stage, bound, cost, rays, repair, sorted_bound


def sample(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.integers(10, 380, n)
    y = rng.uniform(0.25, 0.95, n)
    return np.column_stack((x, np.ceil(x * y).astype(np.int64))).astype(np.int64)


def exhaustive(s, b):
    v = s.rounded

    def groups(seq):
        if not seq:
            return 0
        low = None
        for others in combinations(seq[1:], b - 1):
            ids = [seq[0], *others]
            x, y = v[ids].max(0).tolist()
            k = b * cost(x, y, s.t, s.flat) + groups([i for i in seq if i not in ids])
            low = k if low is None else min(low, k)
        return low

    return groups(list(range(len(v)))) + s.constant


@pytest.mark.parametrize("seed", range(192))
def test_exact_two(seed):
    b = 1 + seed % 6
    v = sample(seed, 2 * b)
    s = Stage(v, seed // 2 % 2, (1, 8, 16, 64, 256)[seed // 3 % 5], bool(seed % 2))
    price, out = repair([tuple(e) for e in s.rounded.tolist()], s.t, s.flat)
    target = exhaustive(s, b)
    assert s.work(out, b) == price + s.constant == target


@pytest.mark.parametrize("seed", range(64))
def test_dual(seed):
    b = 2 + seed % 2
    s = Stage(sample(seed, b * 3), seed // 2 % 2, (1, 8, 16)[seed % 3], bool(seed // 4 % 2))
    optimum = exhaustive(s, b)
    assert s.ideal <= optimum
    initial = np.random.default_rng(seed).permutation(b * 3)
    orders, fees, _ = s.candidates(initial, b)
    assert fees["repair"] == min(fees.values()) >= optimum
    for v in orders.values():
        np.testing.assert_array_equal(np.sort(v), np.arange(b * 3))
    last = 0
    for q in (1, 2, 4, 8):
        record = bound(s, b, q)
        d = s.vectors.shape[1]
        assert record["rays"] == comb(q + d - 1, d - 1)
        assert last <= record["upper_lp"] and record["lower"] <= optimum
        assert record["upper_lp"] - record["lower"] <= 10 + int(1.0e-5 * optimum)
        last = max(record["lower"], last)


@pytest.mark.parametrize("seed", range(32))
def test_dominating(seed):
    v = sample(seed, 24)
    s = Stage(np.sort(v, axis=0), seed % 2, (1, 8, 16)[seed % 3], bool(seed // 2 % 2))
    b = (1, 3, 6, 8)[seed % 4]
    optimum = s.work(np.arange(24), b)
    assert optimum == int(sorted_bound(s.vectors, b).sum()) + s.constant
    assert bound(s, b, 4)["lower"] == optimum
    assert (rays(s.vectors.shape[1], 5).sum(1) == 5).all()


def test_pair_with_ties():
    s = Stage(np.array([[80, 30], [87, 30], [87, 70], [91, 70]], "i8"), 0, 1, False)
    a, idx = repair(s.sizes.tolist(), 0, False)
    assert s.work(idx, 2) == a == exhaustive(s, 2)
    with pytest.raises(ValueError):
        s.work([0, 2, 1, 0], 2)
    with pytest.raises(ValueError):
        s.work(np.arange(4), 3)
    with pytest.raises(ValueError):
        repair([[1, 1]], 0, False)
    with pytest.raises(ValueError):
        Stage(np.array([[80, 95]], "i8"), 1, 8, True)
