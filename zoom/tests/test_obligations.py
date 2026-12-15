from itertools import permutations, product

import numpy as np
import pytest
from scipy.special import softmax

from src.obligations import deadlines, feasible, guard, ranks, schedule


@pytest.mark.parametrize("seed", range(140))
def test_corner_protection(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 7)
    a = rng.integers(-4, 4, n)
    b = a + rng.integers(0, 4, n)
    x = rng.integers(-3, 6, n)
    flags = rng.random(n) > 0.5
    kset = [1, min(3, n), min(5, n), n]
    cut = rng.choice([0, 0.1, 0.25, 0.7, 1])
    corners = np.asarray(list(product(*zip(a, b, strict=True))))
    pos = 1 + np.argsort(np.argsort(-corners, axis=1, kind="stable"), axis=1)
    masses = softmax(corners, axis=1)
    info = ranks(a[None, :], b[None, :])
    np.testing.assert_equal(info.best[0], pos.min(0))
    np.testing.assert_equal(info.worst[0], pos.max(0))
    np.testing.assert_allclose(info.ceiling[0], masses.max(0), atol=1.0e-12)
    d = deadlines(info, flags, kset, cut)
    eligible = np.ones(n, int) * n
    for k in sorted(set(kset), reverse=True):
        possible = pos <= k
        keep = (possible & ((masses > cut) | flags)).any(0) | possible.all(0)
        eligible[keep] = k
    np.testing.assert_equal(eligible, d[0])
    perms = np.array(list(permutations(range(n))))
    valid = perms[(eligible[perms] >= np.arange(1, n + 1)).all(1)]
    ok, order = guard(a[None, :], b[None, :], x[None, :], flags, kset, cut)
    assert bool(ok[0]) == bool(len(valid)) == bool(feasible(d)[0])
    if len(valid):
        p = schedule(d, x[None, :])[0]
        np.testing.assert_equal(p, order[0])
        assert (valid == p).all(1).any()
        assert (x[p].cumsum()[None, :] >= x[valid].cumsum(1)).all()
    else:
        with pytest.raises(ValueError):
            schedule(d, x[None, :])


def test_wide_and_disparate():
    a = np.array([[-4000, 0, -10], [2, 2, 2]])
    f = ranks(a, a)
    assert (f.ceiling > 0).all()
    t = deadlines(f, np.zeros_like(a, bool), [1, 2, 3], 0)
    np.testing.assert_equal(t, [[3, 1, 2], [1, 2, 3]])
    assert feasible(t).all()


def test_no_foreknowledge():
    lo = np.array([[0, 1, -1]])
    hi = np.array([[4, 4, 0]])
    assert not guard(lo, hi, lo, np.ones(3, bool), [1, 2], 0.2)[0][0]
    with pytest.raises(ValueError):
        ranks(hi, lo)
    with pytest.raises(ValueError):
        deadlines(ranks(lo, hi), np.ones(3), [1], 0.2)
    with pytest.raises(ValueError):
        feasible(np.zeros(3))
