from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from src.native import extension
from src.quartet import POLICIES, envelope, solve


def values(rng, n, m):
    x = np.exp(1.7 * rng.normal(size=(n, m, m)))
    x = np.triu(x, 1)
    return x + x.transpose(0, 2, 1)


@pytest.mark.parametrize("m,seed", list(product(range(4, 11), range(4))))
def test_envelope(m, seed):
    rng = np.random.default_rng(seed)
    x = values(rng, 5, m)
    expected = np.zeros((len(x), m))
    exact = expected.copy()
    for s in combinations(range(m), 4):
        i, j, k, t = s
        actual = np.prod([x[:, u, v] for u, v in combinations(s, 2)], axis=0)
        cap = (
            (x[:, i, j] * x[:, k, t]) ** 3
            + (x[:, i, k] * x[:, j, t]) ** 3
            + (x[:, i, t] * x[:, j, k]) ** 3
        ) / 3.0
        expected[:, s] += cap[:, None]
        exact[:, s] += actual[:, None]
    upper = envelope(x)
    assert np.all(upper >= exact - 1e-14)
    # Cancellation slack can be large relative to a very small complement.
    np.testing.assert_array_less(
        np.abs(upper - expected),
        np.square((x**3).sum((1, 2)))[:, None] * np.ones_like(upper) * 5e-10,
    )
    assert np.all(envelope(x, False) >= upper - 1.0e-10 * np.maximum(1.0, upper))
    node = rng.uniform(0.25, 1.5, size=(3, m))
    y = node[:, :, None] * node[:, None, :]
    np.testing.assert_allclose(envelope(y), extension("pivot_law").clique(y, 4), rtol=3e-7)


@pytest.mark.parametrize(
    "seed,policy,period,tight", list(product(range(7), POLICIES, (1, 3, 7), (False, True)))
)
def test_two_decisions(seed, policy, period, tight):
    rng = np.random.default_rng(seed)
    m = 7 + seed * 3
    x = values(rng, 6, m)
    x[1] = 0.0
    z = rng.random(6)
    z[2] = 0.0
    y = rng.exponential(scale=m, size=(6, m))
    y[0] = 0.0
    y[1] = 1.0
    goal = y + z[:, None] * extension("pivot_law").clique(x, 4)
    k = (1, 3, m - 1)
    q = solve(x, y, z, k, policy, period, tight)
    assert np.all(q.lower <= goal + 1e-10 * np.maximum(goal, 1.0))
    assert np.all(q.upper >= goal - 1e-10 * np.maximum(goal, 1.0))
    assert q.fallback[1]
    assert q.groups[2] == 0
    assert np.all(q.groups <= comb(m, 4) * (1 + q.fallback))
    for j in k:

        def ids(a, j=j):
            return np.sort(np.argsort(-a, axis=1, kind="stable")[:, :j], axis=1)

        np.testing.assert_array_equal(ids(q.lower), ids(goal))
        np.testing.assert_array_equal(ids(q.upper), ids(goal))


def test_invalid():
    x = np.ones((2, 6, 6))
    b = np.ones((2, 6))
    f = np.ones(2)
    for k in ([], [7], [0], [1.2]):
        with pytest.raises(ValueError):
            solve(x, b, f, k)
    for h in (np.nan, -0.4, np.inf):
        z = x.copy()
        z[0, 1, 3] = h
        with pytest.raises(ValueError):
            solve(z, b, f, [2])
    for args in ((b, b, f), (x, b[1:], f), (x, b, f[:, None]), (x, b, -f)):
        with pytest.raises(ValueError):
            solve(*args, [2])
