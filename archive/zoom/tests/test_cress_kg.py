import itertools

import numpy as np
import pytest

from src.cress_kg import (
    KERNELS,
    Gaussian,
    correlation,
    enumerate_paths,
    program,
    update,
    value_slow,
)


def sample(rng, dims):
    a, b, c = dims
    edges = (rng.random((a, b)) < 0.5, rng.random((b, c)) < 0.5)
    edges[0][0, 0] = edges[1][0, 0] = True
    return edges


def test_extreme_slopes_and_distant_intersections():
    edges = (np.ones((4, 1), bool), np.ones((1, 1), bool))
    base = np.array([-80.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    s = np.array(
        [
            [-0.7, 0.1, 0.2, 0.3, 0.0, 0.0],
            [0, 0, 0, 0, 0, 0],
            [-1e-100, 0, 0, 1e-100, 0.5, 0],
            [1, 0.1, 0.2, -0.4, 0, 0],
        ]
    )
    g = program(edges)
    gain, _ = g.gains(base, s)
    assert gain[0] > 0.039 and gain[1] == 0
    np.testing.assert_allclose(gain, [value_slow(base[:4], v[:4]) for v in s], atol=2e-14)
    assert g.profile(base)[0] == [1, 4, 5]


def test_whole_envelope_against_direct_integration():
    rng = np.random.default_rng(108)
    for it in range(50):
        sizes = rng.integers(1, 11, 3)
        n = sum(sizes)
        e = sample(rng, sizes)
        p = enumerate_paths(e)
        g = program(e)
        assert len(p) == g.paths
        u = rng.normal(size=n)
        s = rng.normal(size=(9, n))
        if it % 3 == 0:
            s = np.round(s)
            u = np.round(u)
        if it % 5 == 0:
            s[0] = s[0, 0]
        if it % 7 == 0:
            u.fill(0)
        got, work = g.gains(u, s)
        a = u[p].sum(1)
        w = [value_slow(a, v[p].sum(1)) for v in s]
        assert (got >= 0).all() and (work <= 2 * len(p) + 3).all()
        np.testing.assert_allclose(got, w, atol=2e-13)
        for mask in [np.ones(n, bool), rng.random(n) > 0.45, np.zeros(n, bool)]:
            v = np.where(mask, u, -np.inf)
            path, price, marginals = g.profile(v)
            totals = v[p].sum(1)
            assert price == totals.max()
            if np.isfinite(price):
                assert np.array_equal(p[totals.argmax()], path)
            else:
                assert path == [-1, -1, -1]
            best = [totals[(p == j).any(1)].max(initial=-np.inf) for j in range(n)]
            np.testing.assert_allclose(marginals, best)


def test_precision_semigroup():
    rng = np.random.default_rng(8504)
    for i in range(5):
        a = rng.normal(size=(5, 8))
        c = a @ a.T
        m = rng.normal(size=5)
        v, k = m.copy(), c.copy()
        update(m, c, i, -0.24, 2.1)
        update(v, k, i, -0.24, 0.7)
        update(v, k, i, -0.24, 1.4)
        np.testing.assert_allclose([m], [v], atol=1e-14)
        np.testing.assert_allclose(c, k, atol=1e-14)
        update(m, c, i, -0.24)
        assert m[i] == -0.24 and (c[i] == 0).all() and (c[:, i] == 0).all()


def test_shared_and_zero_norm_and_closed():
    rng = np.random.default_rng(938)
    groups = np.array([2, 0, 2, 1, 1, 3])
    x = rng.random((3, 6, 8))
    x[:, 5] = 0
    k = x @ x.swapaxes(1, 2)
    prior = rng.random(6)
    actual = rng.random(6)
    edges = (np.ones((2, 2), bool),) * 2
    g = program(edges)
    for name in KERNELS:
        corr = correlation(name, k, groups)
        assert np.linalg.eigvalsh(corr).min() >= 0.15 - 1e-11
        np.testing.assert_array_equal(np.diag(corr), np.ones(4))
        for order in itertools.permutations(range(4)):
            a, b = (Gaussian(prior, corr, groups, alg) for alg in ("rank", "closed"))
            for j in order:
                for p in (a, b):
                    p.reveal(j, actual[groups == j])
                np.testing.assert_allclose(a.estimate(), b.estimate(), atol=1e-12)
                np.testing.assert_allclose(a.cov, b.cov, atol=1e-12)
            np.testing.assert_array_equal(a.estimate(), actual)
            assert np.isneginf(a.value(g)[0]).all()
            assert a.value(g)[1] == 0
            with pytest.raises(ValueError):
                a.reveal(j, actual[groups == j])


def test_reject_bad_native_inputs():
    e = np.eye(2, dtype=bool)
    with pytest.raises(ValueError):
        program((e, ~np.ones_like(e)))
    with pytest.raises(ValueError):
        program((e, np.eye(3, dtype=bool)))
    g = program((e, e))
    with pytest.raises(ValueError):
        g.gains(np.zeros(6), np.zeros((4, 9)))
    with pytest.raises(ValueError):
        g.profile(np.zeros(3))
    with pytest.raises(ValueError):
        g.gains(np.zeros(6), np.full((2, 6), np.nan))
    with pytest.raises(ValueError):
        g.profile(np.full(6, np.inf))
