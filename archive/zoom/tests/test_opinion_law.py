from itertools import product

import numpy as np
import pytest
from scipy.special import expit, logit

from src.clause_data import Book
from src.opinion_buy import buy, features, fit, order, out_of_fold, permutations, predict
from src.opinion_law import attainable, blend, choose, field, inspect, integrate, show


def chain(g, n, d):
    p, q = np.sort(g.uniform(0.001, 0.999, (2, n, d)), axis=0)
    q[0] = p[0]
    return p, q


def paths(n):
    return np.array(list(product([False, True], repeat=n)))


def probabilities(p, q, x):
    prev = np.c_[np.zeros(len(x), bool), x[:, :-1]]
    cond = np.where(prev[:, :, None], q, p)
    return np.prod(np.where(x[:, :, None], cond, 1 - cond), axis=1)


@pytest.mark.parametrize("seed", range(140))
def test_laws(seed):
    g = np.random.default_rng(seed)
    n = 1 + seed % 9
    d = g.integers(1, 6)
    p, q = chain(g, n, d)
    u, v = chain(g, n, d)
    t = g.uniform()
    x = paths(n)
    a = probabilities(p, q, x)
    b = probabilities(u, v, x)
    raw = a ** (1 - t) * b**t
    z = raw.sum(0)
    zz = raw / z
    log, der, part, dpart = field(p, q, u, v, t)
    np.testing.assert_allclose(np.exp(part), z, atol=1.0e-13, rtol=1.0e-13)
    np.testing.assert_allclose(dpart, (zz * np.log(b / a)).sum(0), atol=2.0e-13)
    r, s = expit(log)
    np.testing.assert_allclose(probabilities(r, s, x), zz, rtol=1.0e-12)
    prev = np.c_[np.zeros(len(x), bool), x[:, :-1]]
    dz = np.where(prev[:, :, None], der[1], der[0]) * (
        x[:, :, None] - np.where(prev[:, :, None], s, r)
    )
    np.testing.assert_allclose(dz.sum(1), np.log(b / a) - dpart, atol=2.0e-13)
    np.testing.assert_allclose(
        field(p, q, u, v, t, True)[0], (1 - t) * logit([p, q]) + t * logit([u, v]), atol=1.0e-12
    )
    np.testing.assert_allclose(integrate(p, q, u, v, t)[2], x.T @ zz, atol=1.0e-13)
    np.testing.assert_allclose(
        integrate(p, q, u, v, t, "gauss", 32), integrate(p, q, u, v, t), atol=1.0e-11, rtol=1.0e-11
    )


@pytest.mark.parametrize("seed", range(110))
def test_attainable(seed):
    g = np.random.default_rng(seed)
    n = 1 + seed % 8
    d = g.integers(1, 6)
    p, q = chain(g, n, d)
    c = g.integers(1, 17, n)
    caps = np.array([0, 5, 20, 45, c.sum()])
    m = g.uniform(size=(n, d)) < 0.5
    views = m & ((m * c[:, None]).cumsum(0)[None] <= caps[:, None, None])
    k, f, z = attainable(p, q, c, caps, views)
    x = paths(n)[1:]
    a = probabilities(p, q, x)
    np.testing.assert_allclose(z, a.sum(0))
    np.testing.assert_allclose(k, ((x @ c)[None, :] <= caps[:, None]) @ a / z, atol=1.0e-13)
    keep = np.all(~x[None, :, :, None] | views[:, None], axis=2)
    np.testing.assert_allclose(f, (keep * a).sum(1) / z, atol=1.0e-13)
    assert np.min(k - f) > -1.0e-14
    assert np.min(np.diff(k[:4], axis=0)) >= 0.0
    with pytest.raises(ValueError):
        attainable(p, q, c, caps, np.ones_like(views))


def test_tiny():
    p = 1.0e-25 * np.ones((10, 1))
    u = np.zeros((1, 10, 1), bool)
    u[0, 2] = True
    k, f, z = attainable(p, p, np.ones(10, int), [1], u)
    np.testing.assert_allclose(z, 1.0e-24)
    np.testing.assert_allclose(k, 1)
    np.testing.assert_allclose(f, 0.1)
    with pytest.raises(ValueError):
        field(p, p, p, p, -0.1)
    with pytest.raises(ValueError):
        field(p, p, p, 0 * p, 0.2)


def data(g):
    n, d = 8, 3
    lengths = g.integers(2, 9, n)
    ptr = np.r_[0, lengths.cumsum()]
    text = tuple(map(str, range(n)))
    spans = tuple("good " * x for x in g.integers(10, 110, ptr[-1]))
    book = Book("unit", tuple(range(d)), (), text, text, spans, ptr)

    def law():
        p, q = chain(g, ptr[-1], d)
        q[ptr[:-1]] = p[ptr[:-1]]
        m = np.empty_like(p)
        for r in book.rows:
            m[r] = integrate(p[r], q[r], p[r], q[r], 0)[2]
        return dict(
            p=p,
            q=q,
            prob=m,
            score=logit(m),
            raw=logit(m),
            guess=g.integers(0, 3, size=(n, d)),
            mentioned=g.uniform(size=(n, d)),
            positive=g.uniform(size=(n, d)),
        )

    return book, law(), law()


@pytest.mark.parametrize("seed", range(32))
def test_mask(seed):
    g = np.random.default_rng(seed)
    book, a, b = data(g)
    active = g.uniform(size=a["guess"].shape) > 0.5
    masked = {k: v.astype(float).copy() for k, v in b.items()}
    for v in masked.values():
        idx = active if len(v) == len(book) else np.repeat(active, np.diff(book.ptr), axis=0)
        v[~idx] = np.nan
    for t, code in [(0.0, "right"), (0.3, "cut_65_35"), (1.0, "left"), (0.7, "right")]:
        x = blend(book, a, b, t, code)
        z = choose(book, a, x, active)
        y = blend(book, a, masked, t, code, active=active)
        for k in z:
            np.testing.assert_array_equal(y[k], z[k])
        v = show(book, y)
        np.testing.assert_array_equal(show(book, y, show(book, a), active), v)
        assert np.all(v[1:] >= v[:-1])
        f = inspect(book, y, v)
        assert np.min(f["value"]) >= 0
        assert np.max(f["ceiling"]) <= 1.0 + 1.0e-12


@pytest.mark.parametrize("seed", range(54))
def test_buyer(seed):
    g = np.random.default_rng(seed)
    n, d = 5, 2
    costs = g.integers(1, 20, (n, d))
    pay = g.normal(size=(n, d))
    groups = order(list(map(str, range(n))))
    sizes = [1, 2, 4, 8, 32]
    actual = buy(groups, costs, pay, sizes)
    random = permutations(groups, costs, sizes, 50)
    for o in groups:
        z = paths(len(o) * d)
        c = costs[o].ravel()
        for i, k in enumerate(sizes):
            take = actual[i, o].ravel()
            bound = c.sum() // k
            assert take @ c <= bound
            assert random[i, o].ravel() @ c <= bound + 1.0e-10
            assert np.isclose(take @ pay[o].ravel(), (z[z @ c <= bound] @ pay[o].ravel()).max())
    np.testing.assert_allclose(random[0], 1.0)


def test_oof():
    g = np.random.default_rng(16)
    book, a, b = data(g)
    first = blend(book, a, b, 0.6)
    y = g.normal(size=a["guess"].shape)
    by, x = features(book, first, show(book, first), a, b, np.ones_like(y))
    assert np.min(np.array(list(by.values()))) >= 0
    d, m = out_of_fold(book.text, x, y)
    assert np.isfinite(np.array(list(predict(x, m).values()))).all()
    for i in range(len(book)):
        changed = y.copy()
        changed[i] += 10
        b, _ = out_of_fold(book.text, x, changed)
        for k in b:
            np.testing.assert_array_equal(d[k][i], b[k][i])
    with pytest.raises(ValueError):
        fit(x, y[:1])
