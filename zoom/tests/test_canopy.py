from itertools import product

import numpy as np
import pytest

from src.canopy import Law, Potential, divided_union, projected, root


@pytest.mark.parametrize("seed", range(30))
def test_laws(seed):
    r = np.random.default_rng(seed)
    d = 2 + seed % 6
    support = np.array(list(product([0, 1], repeat=d)))[::-1, ::-1][::-1].astype(float)
    np.testing.assert_array_equal(support @ 2 ** np.arange(d), np.arange(2**d))
    q = r.uniform(0.01, 0.95, size=(11, d))
    conditional = 1 - np.prod(1 - q, axis=1)
    b = r.uniform(0.08, 0.99, size=11)
    p = q / conditional[:, None] * b[:, None]
    law = Law.from_probabilities(p, b)
    np.testing.assert_allclose(law.t, conditional, atol=1e-12)
    z = (
        np.prod(np.where(support, q[:, None, :], 1 - q[:, None, :]), axis=2)
        * b[:, None]
        / conditional[:, None]
    )
    z[:, 0] = 1 - b
    assert np.allclose(z.sum(1), 1) and np.allclose(z @ support, p)
    table = law.table()
    assert np.allclose(table, z @ ((support @ support.T) == 0))
    assert np.allclose(table[:, 1 << np.arange(d)], 1 - p)
    for k in ("entropy", "common", "sum", "independent"):
        calc = law.table(k)
        assert np.all(law.table("sum") <= calc + 1e-12)
        assert np.all(law.table("common") >= calc - 1e-12)
    x = r.uniform(size=p.shape)
    value = law.value(x)
    truth = (np.prod(np.where(support, 1 - x[:, None, :], 1), axis=2) * z).sum(1)
    np.testing.assert_allclose(value, truth)
    for j in range(d):
        a, c = x.copy(), x.copy()
        a[:, j] = 0
        c[:, j] = 1
        np.testing.assert_allclose(law.derivative(x)[:, j], law.value(c) - law.value(a), atol=2e-15)
    assert np.max(law.residual()) < 1e-13


@pytest.mark.parametrize("seed", range(24))
def test_potential(seed):
    r = np.random.default_rng(seed)
    n, m = 13, 8
    p = r.random((n, m, m)) * (1 - np.eye(m))
    b = r.random((n, m))
    law = Law.from_probabilities(p, b)
    cost = Potential(r.normal(size=n), r.normal(size=(n, m)), law).check()
    x = r.random((n, m))
    x[0, 0] = 1
    x[1, :2] = 1
    grad = cost.gradient(x)
    for i in range(m):
        a, c = x.copy(), x.copy()
        a[:, i] = 0
        c[:, i] = 1
        assert np.allclose(cost.integral(c) - cost.integral(a), grad[:, i])
    exact = law.table()
    for depth in (0, 1, 4, 8, 16, 32):
        rough = Law.from_probabilities(p, b, depth)
        diff = np.abs(exact - rough.table())
        assert np.all(diff.max(axis=2) <= rough.union * (m * (m - 1)) * 2 ** (-depth - 2) + 5e-14)


def test_empty_and_full():
    p = np.array([[0, 0, 0], [0.4, 0, 0.1], [0.3, 0.3, 0.3], [0.4, 0.4, 0.4], [0, 0.5, 1]])
    union = np.array([0.88, 1, 0.1, 0.79, 0.42])
    expected = [0, 0.5, 0.3, 0.79, 1]
    assert np.allclose(projected(p, union), expected)
    complete = Law.from_probabilities(p, union)
    assert np.allclose(complete.t[:3], [0, 0, 1])
    assert np.allclose(complete.table()[:, -1], 1 - np.array(expected))
    assert np.allclose(complete.table()[1], 1 - np.array([0, 0.4, 0, 0.4, 0.1, 0.5, 0.1, 0.5]))
    assert np.allclose(complete.table()[2, 1:], 0.7)
    assert np.allclose(complete.table("none"), 1)
    assert np.allclose(root(np.array([0.3, 0.2, 0.5])), 0)
    assert np.allclose(divided_union(0, np.array([0.3, 0.2, 0.5])), 1)
    assert np.allclose(complete.cut(slice(2, 4)).table(), complete.table()[2:4])


@pytest.mark.parametrize("bad", [[-0.1, 0.4], [0, 1.1], [float("inf"), 1], [0.2, float("nan")]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        Law.from_probabilities(np.array(bad), 0.2)
    with pytest.raises(ValueError):
        root(np.array([0.01, 0.3]))
    with pytest.raises(ValueError):
        Law.from_probabilities(np.ones((5, 4)), np.ones(4))


def test_unidentifiable():
    # The two laws have equal marginals and equal chance of at least one rival.
    sets = np.arange(8)
    contains = (sets[:, None] & (1 << np.arange(3))) > 0
    a = np.zeros(8)
    b = np.zeros(8)
    a[[1, 6]] = 0.5
    b[[2, 5]] = 0.5
    assert np.array_equal(a @ contains, b @ contains) and a[0] == b[0] == 0
    alive = (sets & 6) == 0
    assert a @ alive == 0.5 and b @ alive == 0
    model = Law.from_probabilities(a @ contains, 1)
    assert 0 < model.table()[6] < 0.5
