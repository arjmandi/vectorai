from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from src.clause_data import Book
from src.nonempty_features import describe
from src.nonempty_fit import MODES, edge_count, fit, law, score, training
from src.obligation import Inputs


def exact(u, k, v, h):
    y = np.array(list(product([0.0, 1.0], repeat=len(u))))
    pair = np.roll(y, 1, axis=1) * y
    pair[:, 0] = 0
    e = y @ u + pair @ k
    tangent = y @ v + pair @ h
    rows = []
    slopes = []
    parts = []
    dp = []
    for b in (1, 0):
        zz = logsumexp(e[b:])
        p = softmax(e[b:])
        t = p @ tangent[b:]
        parts.append(zz)
        dp.append(t)
        for f in (y, pair):
            rows.append(p @ f[b:])
            slopes.append((p * (tangent[b:] - t)) @ f[b:])
    return np.array(rows + slopes), np.array(parts + [parts[0] - parts[1]] + dp + [dp[0] - dp[1]])


@pytest.mark.parametrize("seed", range(140))
def test_exact(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 9
    u, k, v, h = g.normal(size=(4, n)) * [1.0]
    u *= 5
    k *= 3
    if seed % 3 == 0:
        k = abs(k)
    j = 1 + seed % (n - 1)
    cuts = [0, j, n]
    a, z = law(u, k, cuts, (v, h))
    f, b = law(u, k, cuts)
    np.testing.assert_allclose(f, a[:8], atol=1.0e-13)
    np.testing.assert_allclose(b, z[:3], atol=1.0e-13)
    for i, r in enumerate([slice(0, j), slice(j, n)]):
        p, q = exact(u[r], k[r], v[r], h[r])
        np.testing.assert_allclose(z[:, i], q, atol=5.0e-13)
        np.testing.assert_allclose(a[[0, 1, 2, 3, 8, 9, 10, 11], r], p, atol=5.0e-13)
        assert np.isclose(a[6, r].sum(), 1.0)
        assert np.isclose(a[14, r].sum(), 0.0)
        # Each Hessian is positive semidefinite even if some edges repel.
        assert a[8, r] @ v[r] + a[9, r] @ h[r] > -1.0e-12
        assert a[10, r] @ v[r] + a[11, r] @ h[r] > -1.0e-12
    eps = 5.0e-6
    left = law(u - eps * v, k - eps * h, cuts)[0]
    right = law(u + eps * v, k + eps * h, cuts)[0]
    np.testing.assert_allclose((right - left) / (2 * eps), a[8:], atol=1.0e-8)
    np.testing.assert_allclose(z[3], np.add.reduceat(a[0] * v + a[1] * h, cuts[:-1]), atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 64, 2048, 8192])
@pytest.mark.parametrize("offset", [50.0, 350.0, 999.0, 4000.0])
def test_rare(n, offset):
    u = -np.full(n, offset)
    z = np.zeros_like(u)
    a, p = law(u, z, [0, n], (np.ones_like(u), z))
    np.testing.assert_allclose(a[0], 1.0 / n, atol=1.0e-13)
    np.testing.assert_allclose(a[1], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(p[0], np.log(n) - offset, atol=1.0e-9)
    np.testing.assert_allclose(p[3], 1.0)
    assert np.isfinite(a).all()


def study(seed):
    g = np.random.default_rng(seed)
    n = 8
    ptr = np.r_[0, g.integers(3, 10, n).cumsum()]
    length = ptr[-1]
    d = g.integers(1, 5)
    doc = tuple(map(str, range(n)))
    book = Book("unit", tuple(range(d)), (), doc, doc, tuple("a b" for _ in range(length)), ptr)
    shared = Inputs.shared(book, g.normal(size=(2, length, d, 4)))
    lexical = Inputs.external(book, g.normal(size=(length, d)), g.normal(size=(n, d, 3)))
    f = describe(book, dict(shared=shared, lexical=lexical))
    y = g.uniform(size=shared.score.shape) < 0.4
    y[0, 0] = True
    return book, f, y


@pytest.mark.parametrize("seed", range(14))
@pytest.mark.parametrize("kind", MODES)
def test_gradient(seed, kind):
    g = np.random.default_rng(seed)
    book, f, y = study(seed)
    which = np.arange(len(book)) < 5
    sample = training(f, y, which, kind == "all")
    dim = sample.x.shape[1] + 1 + edge_count(kind, sample.k.shape[1])
    beta = g.normal(size=dim) * 0.2
    v = g.normal(size=dim)
    eps = 1.0e-6
    x, d = sample.loss(beta, kind, 3.0)
    left = sample.loss(beta - eps * v, kind, 3.0)[0]
    right = sample.loss(beta + eps * v, kind, 3.0)[0]
    assert np.isclose((right - left) / (2 * eps), v @ d, rtol=1.0e-7, atol=1.0e-7)
    assert left + right >= 2 * x - 1.0e-12
    y2 = y.copy()
    y2[book.ptr[5] :] = ~y2[book.ptr[5] :]
    alternate = training(f, y2, which, kind == "all")
    assert np.array_equal(sample.y, alternate.y)
    assert np.array_equal(sample.x, alternate.x)
    np.testing.assert_array_equal(f.scatter(y.ravel()[f.flat]), y)


@pytest.mark.parametrize("kind", MODES)
def test_full(kind):
    book, f, y = study(11)
    sample = training(f, y, np.ones(len(book), bool), kind == "all")
    sol, track = fit(sample, kind + "_16")
    assert track["converged"] == 1
    unary, k = score(f, sol)
    assert np.min(k) >= 0
    a, z = law(unary, k, f.cuts)
    assert np.all(a[5] >= a[4])
    assert np.isfinite(z).all()


def test_invalid():
    for cuts in ([1, 2], [0, 2, 1], [0, 1, 1, 2], [0, 3], [0, -4, 2], [2]):
        with pytest.raises(ValueError):
            law(np.ones(2), np.ones(2), cuts)
    with pytest.raises(ValueError):
        law(np.ones(2), np.ones(1), [0, 2])
    with pytest.raises(ValueError):
        law(np.ones(2), np.ones(2), [0, 2], (np.zeros(1), np.ones(2)))
    with pytest.raises(ValueError):
        law(np.ones(2), np.array([np.nan, 2]), [0, 2])
