from itertools import product
from math import comb

import numpy as np
import pytest

from src.discount_curve import discounts, expected
from src.review_gradient import diagonal, evaluate, opening


def all_values(p, a, b, mask, k):
    """Independent enumeration under each hypothesis, including off-support replies."""
    n = len(p) - 1
    active = np.flatnonzero(mask)
    count = len(active)
    # Row h contains joint probability of each transcript and hypothesis h.
    joint = p[:, None] * np.ones((n + 1, a.shape[-1] ** count))
    if count:
        outcomes = np.array(list(product(range(a.shape[-1]), repeat=count)))
        for j, i in enumerate(active):
            z = np.broadcast_to(a[i, outcomes[:, j]], joint.shape).copy()
            z[i] = b[i, outcomes[:, j]]
            joint *= z
    top = np.sort(joint[:n], axis=0)[::-1][:k]
    return discounts(k)[: len(top)] @ top.sum(1)


def model(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 7))
    m = int(g.integers(1, 4))
    a = g.integers(0, 6, (n, m)).astype(float)
    b = g.integers(0, 6, (n, m)).astype(float)
    a[:, 0] += 1
    b[:, -1] += 1
    a /= a.sum(1, keepdims=True)
    b /= b.sum(1, keepdims=True)
    p = g.integers(0, 5, n + 1).astype(float)
    p[-1] += 1
    p /= p.sum()
    return p, a, b


@pytest.mark.parametrize("seed", range(192))
def test_exact_integration_against_all_orders(seed):
    p, a, b = model(seed)
    n = len(a)
    k = 1 + seed % 9
    masks = np.array(list(product([False, True], repeat=n)))
    vals = np.array([all_values(p, a, b, h, k) for h in masks])
    points = np.vstack(
        [np.zeros(n), np.ones(n), np.random.default_rng(seed + 17).uniform(size=(3, n))]
    )
    y, g = evaluate(p[None], a, b, points, k)
    w = np.where(masks, points[:, None], 1 - points[:, None])
    np.testing.assert_allclose(y[0], w.prod(-1) @ vals, atol=5.0e-13)
    h = []
    for i in range(n):
        include = masks[:, i]
        tail = vals[include] - vals[~include]
        prob = np.delete(w[:, include, :], i, axis=-1).prod(-1)
        np.testing.assert_allclose(g[0, :, i], prob @ tail, atol=5.0e-13)
        h.append(
            sum(
                t / (n * comb(n - 1, s - 1))
                for t, s in zip(tail, masks[include].sum(1), strict=True)
            )
        )
    z = diagonal(p[None], a, b, k=k)
    np.testing.assert_allclose(z[0], h, atol=5.0e-13)
    assert abs(z.sum() - (vals[-1] - vals[0])) < 5e-13
    np.testing.assert_allclose(opening(p[None], a, b, k), g[:, 0], atol=5e-13)


@pytest.mark.parametrize("seed", range(42))
def test_large_prefix_and_mass(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 33
    d = seed % 31 + 1
    p = g.dirichlet(np.ones(n + 1), 3)
    a = g.dirichlet(0.3 * np.ones(7), (3, n))
    b = g.dirichlet(0.5 * np.ones(7), (3, n))
    points = np.arange(n) < np.arange(n + 1)[:, None]
    y, h = evaluate(p, a, b, points, d)
    cmp = expected(p, a, b, np.arange(n + 1), k=d)
    np.testing.assert_allclose(y, cmp, atol=1.0e-12)
    np.testing.assert_allclose(h[:, np.arange(n), np.arange(n)], np.diff(y, axis=1), atol=1e-12)
    np.testing.assert_allclose(h[:, 0], opening(p, a, b, d), atol=1.0e-12)
    amount = diagonal(p, a, b, k=d)
    np.testing.assert_allclose(amount.sum(1), y[:, -1] - y[:, 0], atol=1e-12)
    assert h.min() >= -1e-12


def test_repeated_levels_and_zero_mass():
    x = np.array([[0.25, 0.25, 0, 0.5]])
    a = np.full(4, 0.25)
    y, g = evaluate(x, a, a, [[0.5, 0.5, 0.5]])
    assert np.allclose(g, 0) and np.allclose(y, 0.25 * discounts(2).sum())
    for bad in [[[0, -1, 0]], [[1, 1]], [[0, np.nan, 0]]]:
        with pytest.raises(ValueError):
            evaluate(x, a, a, bad)
    with pytest.raises(ValueError):
        diagonal(x, a, a, 0)
