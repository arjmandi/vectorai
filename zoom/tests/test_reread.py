"""Independent finite-sample integrations, without polynomial identities."""

from itertools import combinations, product

import numpy as np
import pytest

from src.reread import Forecast, schedule


def instance(seed, *, n=5, m=3, rows=1, b=2):
    rng = np.random.default_rng(seed)
    w = rng.integers(1, 6, (rows, n)).astype(float)
    p = rng.integers(1, 5, (rows, n, b)).astype(float)
    r = rng.integers(0, 6, (rows, n, b)).astype(float)
    r[:, :, 0] += 1
    for a in p, r:
        a /= a.sum(2, keepdims=True)
    table = np.tril(rng.random((rows, m + 1, m + 1)))
    table[:, 0] = 0
    table /= table.sum((1, 2), keepdims=True)
    return w, p, r, table


def exhaustive(inputs, reveal, cuts):
    w, p, r, count = [a[0] for a in inputs]
    out = np.zeros((len(cuts), 2))
    total = 0.0
    # Enumerate (total number, actual supporting subset, actual outcomes).
    for t, h in zip(*np.nonzero(count), strict=True):
        sets = list(combinations(range(len(w)), h))
        z = sum(w[list(s)].prod() for s in sets)
        for sites in sets:
            a = count[t, h] * w[list(sites)].prod() / z
            for y in product(range(p.shape[-1]), repeat=len(reveal)):
                odds = w.copy()
                prob = float(a)
                for i, b in zip(reveal, y, strict=True):
                    odds[i] *= r[i, b] / p[i, b]
                    prob *= (r if i in sites else p)[i, b]
                order = np.argsort(-odds, kind="stable")
                total += prob
                for j, k in enumerate(cuts):
                    n = len(set(order[:k]).intersection(sites))
                    out[j, 0] += prob * (n == t)
                    out[j, 1] += prob * n / t
    assert total == pytest.approx(1)
    return out


@pytest.mark.parametrize("seed", range(20))
def test_exact_batch_and_single(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed % 3
    inputs = instance(seed, n=n)
    cuts = tuple(range(1, n + 1))
    f = Forecast(*inputs, cuts=cuts)
    order = rng.permutation(n)[None]
    values = f.values(order, list(range(n + 1)))[0]
    for k in range(n + 1):
        wanted = exhaustive(inputs, order[0, :k], cuts)
        np.testing.assert_allclose(values[k], wanted, atol=2e-12, rtol=0)
    gains = f.gains()[0]
    for i in range(n):
        wanted = exhaustive(inputs, [i], cuts) - values[0]
        np.testing.assert_allclose(gains[i], wanted, atol=2e-12, rtol=0)
    assert np.diff(values, axis=0).min() >= -1e-12
    assert np.diff(values, axis=1).min() >= -1e-12
    assert not gains[:, -1].any()


@pytest.mark.parametrize("seed", range(56))
def test_32_way_properties(seed):
    rng = np.random.default_rng(216 + seed)
    x = instance(seed, n=32, m=4, rows=2, b=5)
    net = Forecast(*x)
    order = np.array([rng.permutation(32) for i in range(2)])
    y = net.values(order, [0, 1, 3, 7, 16, 24, 32])
    dy = net.gains()
    assert np.all(dy >= 0)
    np.testing.assert_allclose(dy[np.arange(2), order[:, 0]], y[:, 1] - y[:, 0], atol=2e-12)
    assert np.all(np.diff(y, 1) >= -1e-10)  # fraction is at least complete
    for axis in (1, 2):
        assert np.min(np.diff(y, axis=axis)) >= -1e-11
    # Change purchase order with the same set. Renumber response categories as well.
    w, p, r, q = x
    x2 = Forecast(w, p[:, :, ::-1], r[:, :, ::-1], q)
    y2 = x2.values(order[:, ::-1], [0, 32])
    np.testing.assert_allclose(y2, y[:, [0, -1]], atol=2e-12)
    y3 = Forecast(w * 1e-5, p, r, q).values(order, [0, 1, 3, 7, 16, 24, 32])
    np.testing.assert_allclose(y3, y, atol=1e-11)


def test_all_missing_constant_and_impossible():
    w, p, r, q = instance(123, n=5)
    order = np.arange(5)[None]
    q.fill(0)
    q[0, 3, 0] = 1
    net = Forecast(w, p, r, q, cuts=[1, 3])
    assert not net.gains().any()
    assert not net.values(order, [0, 1, 5]).any()
    q.fill(0)
    q[0, 3, 2] = 1
    net = Forecast(w, p, r, q, cuts=[1, 3, 5])
    assert not net.gains()[..., 0].any()
    assert not net.values(order, [0, 1, 5])[..., 0].any()
    np.testing.assert_allclose(net.values(order, [0, 1, 5])[:, :, -1, 1], 2 / 3)
    const = Forecast(w, p, p, q, cuts=[1, 3, 5])
    assert not const.gains().any()
    y = const.values(order, [0, 1, 5])
    np.testing.assert_allclose(y[:, 0], y[:, -1], atol=1e-12)


def test_joint_is_not_additive():
    # Exactly one of the two sites. A highly informative observation at
    # either site makes the other almost redundant.
    w = np.ones((1, 2))
    p = np.array([[[0.99, 0.01], [0.99, 0.01]]])
    r = p[:, :, ::-1]
    q = np.zeros((1, 2, 2))
    q[0, 1, 1] = 1
    net = Forecast(w, p, r, q, cuts=[1])
    y = net.values(np.array([[0, 1]]), [0, 1, 2])[0, :, 0, 0]
    np.testing.assert_allclose(y, [0.5, 0.99, 0.99])
    np.testing.assert_allclose(net.gains()[0, :, 0, 0], [0.49, 0.49])
    np.testing.assert_allclose(net.posterior(np.array([[1, -1]])), [[99, 1]])


@pytest.mark.parametrize("seed", range(60))
def test_hard_allocation(seed):
    rng = np.random.default_rng(seed)
    p = rng.integers(1, 385, size=(4, 4))
    order = np.stack([rng.permutation(4) for _ in range(4)])
    steps = [0, 1, 3, 4]
    # Integral-scaled utility to check exact choice including non-concave actions.
    v = rng.integers(100, 10000, size=(4, 4)).astype(float) / 2**20
    cap = 1 + seed % 7
    z = schedule(order, steps, p, v, cap)
    c = np.column_stack([np.zeros(4, int), np.take_along_axis(p, order, axis=1).cumsum(1)])
    actions = np.array(list(product(range(4), repeat=4)))
    score = v[np.arange(4), actions].sum(1)
    fees = ((c[:, steps][np.arange(4), actions] + 1) // 2).sum(1)
    eligible = fees <= z.quota // 2
    assert score[eligible].max() == v[np.arange(4), np.searchsorted(steps, z.choices)].sum()
    assert z.tokens == p[z.paid].sum() <= z.quota
    assert schedule(order, steps, p, v, 0).tokens == 0
    assert schedule(order, steps, p, v, 8).tokens == p.sum()


def test_invalid():
    x = instance(41, n=5)
    valid = Forecast(*x, cuts=[2, 5])
    for i in range(4):
        z = [v.copy() for v in x]
        z[i].flat[0] = np.nan
        with pytest.raises(ValueError):
            Forecast(*z, cuts=[2, 5])
    with pytest.raises(ValueError):
        Forecast(*x, cuts=[3, 2])
    with pytest.raises(ValueError):
        valid.values(np.array([[0, 1, 2, 2, 4]]), [1, 2])
    with pytest.raises(ValueError):
        valid.values(np.arange(5)[None], [2, 1])
    with pytest.raises(ValueError):
        valid.posterior(np.full((1, 5), 2))
    with pytest.raises(ValueError):
        schedule(np.arange(5)[None], [0, 5], np.ones((1, 5), int), np.ones((1, 2)), 9)
