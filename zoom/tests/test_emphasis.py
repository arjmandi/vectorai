from itertools import product

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.emphasis import PLANS, baseline, choose, feasible, protect, reserve
from src.portrait import Chapter


def artificial(seed=0):
    rng = np.random.default_rng(seed)
    n, v, r = 25, 15, 7
    z = (rng.random((n, v)) < 0.18).astype(float)
    cost = rng.integers(1, 63, n)
    lex = rng.integers(0, 5, n) + cost - 1
    rate = rng.random(n)
    pairs = rng.exponential(size=(v, r))
    y = pairs.mean(1, keepdims=True)
    shuffled = rng.permuted(pairs, axis=1)
    return Chapter(csr_matrix(z), cost, pairs, y, y, y, shuffled).check(), lex, rate


def test_minimum():
    rng = np.random.default_rng(77)
    for n in range(1, 10):
        bits = np.array(list(product([0, 1], repeat=n)))
        a = rng.integers(1, 8, n)
        b = rng.integers(0, 9, n)
        costs = bits @ a
        mass = bits @ b
        for want in range(0, b.sum() + 1):
            ix = reserve(a, b, np.arange(n), want)
            assert a[ix].sum() == costs[mass >= want].min()
            assert b[ix].sum() == mass[costs == a[ix].sum()].max()
    with pytest.raises(ValueError):
        reserve(a, b, np.arange(n), b.sum() + 1)
    assert reserve(np.array([2, 2]), np.array([1, 1]), np.arange(2), 1) == [0]


def test_lookahead_and_early_payment():
    cost = np.array([3, 5, 5, 2])
    core = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]], bool)
    used = core[0].copy()
    local, valid = feasible(used, core, cost, [8, 9, 13])
    assert np.array_equal(local, [False, True, True, True])
    assert np.array_equal(valid, [False, True, False, False])
    used[1] = True
    assert not feasible(used, core, cost, [8, 9, 13])[1].any()
    used[3] = True
    with pytest.raises(ValueError):
        feasible(used, core, cost, [10, 10, 14])


@pytest.mark.parametrize("seed", range(7))
def test_traces(seed):
    d, lex, rate = artificial(seed)
    prior = baseline(d.size, rate)
    for name, p in PLANS.items():
        core = protect(d.size, lex, prior, p.fourths)
        got = list(choose(d, rate, prior, core, p))
        m = np.stack([r[0] for r in got])
        assert (m[:-1] <= m[1:]).all()
        assert (m @ d.size <= np.array([64, 144, 256])).all()
        assert (core <= m).all()
        assert ((m & prior) @ lex * 4 >= (prior @ lex) * p.fourths).all()
        assert all(0 <= b <= a for _, b, a in got)
        if name in ("repeat", "portrait", "distance", "average", "shuffled"):
            for row, (ix, _) in zip(m, d.path(name), strict=True):
                np.testing.assert_array_equal(np.flatnonzero(row), ix)
    with pytest.raises(ValueError):
        protect(d.size, lex, ~prior, (2, 1, 4))


def test_empty_slots_no_distances():
    cost = np.array([100, 800])
    rate = np.array([1.0, 2.0])
    prior = baseline(cost, rate)
    w = np.zeros((2, 1))
    d = Chapter(csr_matrix(np.zeros((2, 2))), cost, w, w, w, w, w).check()
    for p in PLANS.values():
        core = protect(cost, np.zeros(2, int), prior, p.fourths)
        views = np.stack([m for m, _, _ in choose(d, rate, prior, core, p)])
        np.testing.assert_array_equal(views, prior)
