from itertools import product

import numpy as np
import pytest

from src.excerpt_kernel import kernel
from src.word_graph import diffuse, graph

pytest.importorskip("pybind11")


def runs(mask):
    return [
        len(a)
        for a in np.split(
            np.flatnonzero(mask), np.flatnonzero(np.diff(np.flatnonzero(mask)) > 1) + 1
        )
        if len(a) > 0
    ]


def valid(mask, cap, num, least):
    r = runs(mask)
    return sum(r) <= cap and len(r) <= num and min(r, default=least) >= least


def score(mask, u, g, fee, target):
    return (mask @ u + (mask[1:] & mask[:-1]) @ g - fee * len(runs(mask))) / (target + mask.sum())


@pytest.mark.parametrize("seed", range(140))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 9
    cap = int(rng.integers(0, n + 3))
    num = int(rng.integers(1, 6))
    least = 1 + seed % 4
    u = rng.normal(0.6, 1.0, n)
    g = rng.normal(0.1, 0.4, n - 1)
    if seed % 3 == 0:
        u = np.round(u)
        g = np.round(g)
    target = 2.0 + seed % 5
    fee = seed % 4 * 0.25
    sets = [
        np.array(mask)
        for mask in product([False, True], repeat=n)
        if valid(np.array(mask), cap, num, least)
    ]
    first = sets[rng.integers(len(sets))] if seed % 3 == 1 else sets[0]
    required = np.flatnonzero(first).tolist()
    exact = max(score(z, u, g, fee, target) for z in sets if np.all(z[first]))
    for method, proposals in [(0, 1), (1, 3), (2, 1), (2, 8)]:
        path, obj, _, _, cert, error, _ = kernel().optimize(
            u, g, cap, num, least, target, fee, required, method, proposals
        )
        a = np.isin(np.arange(n), path)
        assert np.all(a[first]) and valid(a, cap, num, least)
        assert path == np.flatnonzero(a).tolist()
        assert abs(score(a, u, g, fee, target) - obj) < 1.0e-10
        assert abs(obj - exact) < 1.0e-10
        if cert:
            assert error <= 1.0e-11


@pytest.mark.parametrize("seed", range(40))
def test_random_paths(seed):
    rng = np.random.default_rng(433 + seed)
    n = 140 + seed
    u = rng.exponential(0.4, n)
    g = rng.exponential(0.2, n - 1)
    x = kernel().optimize(u, g, 16, 2, 6, 9.0, 0.8)
    args = (u, g, 79, 6, 4, 44.0, 0.9, x[0])
    full = kernel().optimize(*args, method=0)
    fast = kernel().optimize(*args, method=2)
    assert fast[0] == full[0]
    assert abs(fast[1] - full[1]) < 1.0e-10
    assert fast[3] <= full[3]


def test_conditions():
    known = kernel().optimize
    for required in [[2], [1, 1], [1, 0], [4], [-1], [0, 2]]:
        with pytest.raises(ValueError):
            known([1, 0, 2], [0, 1], 2, 1, 2, 1.0, 0.1, required)
    with pytest.raises(ValueError):
        known([1, 0], [np.nan], 3, 2, 1, 1.0, 0.1)


def test_diffusion():
    terms = "One team always meets a little team at the park".split()
    n = len(terms)
    rng = np.random.default_rng(73)
    ix = rng.integers(n, size=(n, 4))
    mass = rng.random((n, 4))
    p, d = graph(terms, ix, mass)
    w = d[:, None] * p.toarray()
    np.testing.assert_allclose(w, w.T, atol=1.0e-12)
    np.testing.assert_allclose(p.toarray().sum(1), 1.0)
    x = rng.standard_normal((n, 3))
    exact = np.linalg.solve(np.eye(n) - 0.6 * p.toarray(), 0.4 * x)
    for r in [1, 3, 14, 24]:
        z, gap, t = diffuse(p, x, 0.6, steps=r)
        assert t <= r and np.max(np.abs(z - exact)) <= gap + 1.0e-12
        assert (z <= x.max(0) + 1.0e-12).all() and (z >= x.min(0) - 1.0e-12).all()
