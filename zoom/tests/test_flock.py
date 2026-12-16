from itertools import product

import numpy as np
import pytest

from src.flock import POWERS, accuracy, exhaustive, include, record, remove


def population(n, m=1, seed=5):
    r = np.random.default_rng(seed)
    q = r.dirichlet(np.array([1.0, 2.0, 0.5, 2.0]), size=n)
    p = r.random((n, m))
    return q, p


@pytest.mark.parametrize("n,k", list(product(range(1, 6), [0, 1, 3])))
def test_exhaustive(n, k):
    q, p = population(n, 2, n * 100 + k)
    alpha = POWERS[k]
    exact = record(p, q, [alpha], True)
    prior = record(p, q, [alpha], False)
    for j in range(p.shape[1]):
        for kind in (0, 1):
            v = exhaustive(q, p[:, j], alpha, kind == 0)
            np.testing.assert_allclose(v, exact[kind, 0, :, j], rtol=3e-13)
            for i in range(n):
                y = exhaustive(q[: i + 1], p[: i + 1, j], alpha, kind == 0)
                assert abs(y[-1] - prior[kind, 0, i, j]) < 1e-13


@pytest.mark.parametrize("n,k", list(product((2, 7, 48, 100, 200), (1, 5))))
def test_no_lookahead(n, k):
    q, p = population(n, 16, n * k)
    a = record(p, q)
    b = record(p, q, batch=True)
    m = np.random.default_rng(k).permutation(n)
    np.testing.assert_allclose(record(p[m], q[m], batch=True), b[:, :, m], rtol=1e-12)
    z = n // 2
    assert np.array_equal(a[:, :, :z], record(p[:z], q[:z]))
    np.testing.assert_allclose(a[:, :, 0], np.broadcast_to(p[0], a[:, :, 0].shape), rtol=1e-12)
    np.testing.assert_allclose(a[:, :, -1], b[:, :, -1], rtol=1e-12)
    np.testing.assert_allclose(b[1, 0], p)
    assert np.max(a[0, 0] - p) < 1e-13
    assert np.min(a[1] - p) > -1e-13


@pytest.mark.parametrize("n", (2, 7, 16, 128))
def test_exclusion(n):
    q, p = population(n, 4)
    q[:] = [0.0, 0.0, 1.0, 0.0]
    a = record(p, q, batch=True)
    assert np.max(a[0].sum(1)) <= 1.0 + 1e-12
    np.testing.assert_allclose(a[0, 0], a[0, 4])
    b = record(1.0e-7 + (1 - 2.0e-7) * np.round(p), q)
    assert np.min(b) >= 0


def test_cancellation():
    u = np.array([[0.25] * 4, [0.25] * 4])
    q = accuracy(u, np.array([1.0 - 1.0e-7, 1.0e-7]), 0)
    assert q["divided"] > 0.01
    assert q["positive"] < 1e-13
    a = [1.0] + [0.0] * 15
    for o in ([2.0, 3.0, 5.0, 8.0], [20.0, 12.0, 16.0, 3.0]):
        assert remove(include(a, o), o) == a
        a = include(a, o)


def test_guards():
    q, p = population(7, 3)
    for x, y, z in [
        (p[:0], q[:0], [1]),
        (p, q[:-1], [1]),
        (p, q.T, [1]),
        (p, q * 2, [1]),
        (p * 0, q, [1]),
        (p + 1, q, [1]),
        (p, q, [0.9]),
        (p, q, []),
        (p, q, [np.nan]),
        (p, q, [33]),
    ]:
        with pytest.raises(ValueError):
            record(x, y, z)
    with pytest.raises(ValueError):
        exhaustive(q[:0], p[:0, 0], 1, True)
    with pytest.raises(ValueError):
        accuracy(q, p[:, 0], 7)
