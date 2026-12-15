"""Independent enumeration over hidden sets and all possible review replies."""

from itertools import combinations, permutations, product

import numpy as np
import pytest

from src.offer_sets import compress, expected, likelihood


def exhaustive(z, p, q, fee, r, k, h, tau):
    # For every possible hidden set, integrate actual probabilities of
    # observing each reply vector conditional on that exact set.
    m = len(z)
    masks = []
    sizes = []
    for c in range(1, 5):
        for g in combinations(range(m), c):
            masks.append(np.isin(np.arange(m), g))
            sizes.append(c)
    mask = np.array(masks)
    co = np.array(sizes) - 1
    mass = np.exp(mask @ z)
    mass /= np.bincount(co, weights=mass)[co]
    f = np.zeros((3, 4))
    widths = np.arange(r)
    for result in product(range(p.shape[-1]), repeat=r):
        code = np.asarray(result, int)
        a, b = p[widths, code], q[widths, code]
        chance = mass * np.where(mask[:, :r], b, a).prod(1)
        u = z.copy()
        u[:r] += np.log(b / a)
        order = np.argsort(-u, kind="stable")
        disc = np.argsort(-(u - np.log(np.expm1(fee / tau))), kind="stable")
        last = np.max(mask[:, order] * np.arange(1, m + 1), 1)
        spent = np.max(mask[:, disc] * fee[disc].cumsum(), 1)
        for i, col in enumerate((last <= k, last <= h, np.exp(-spent / tau))):
            f[i] += np.bincount(co, weights=chance * col)
    return f


@pytest.mark.parametrize("seed", range(80))
def test_exact(seed):
    g = np.random.default_rng(seed)
    n = 4 + seed % 5
    k = int(g.integers(1, n))
    h = int(g.integers(k, n + 1))
    r = int(g.integers(1, min(n + 1, 5)))
    bins = 2 + seed % 2
    z = g.normal(size=n)
    p, q = g.dirichlet(np.full(bins, 0.7), size=(2, r))
    if seed % 7 == 0:
        q = p.copy()
    if seed % 3 == 0:
        z[:] = 0.0
    if seed % 4 == 0:
        p[1:] = p[0]
        q[1:] = q[0]
    fee = g.integers(3, 190, size=n)
    if seed % 4 == 1:
        fee[:] = 50
    w = np.arange(r + 1)
    f = expected(z[None], p[None], q[None], fee[None], w, k, h, 185.0)[0]
    assert np.diff(f, axis=0).min() > -1.0e-11
    for d in (0, r // 2, r):
        b = exhaustive(z, p, q, fee, d, k, h, 185.0)
        np.testing.assert_allclose(f[d], b, rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.parametrize("seed", range(47))
def test_finer(seed):
    g = np.random.default_rng(seed)
    p, q = g.dirichlet(np.full(16, 0.4), size=(2, 2, 12))
    z = g.normal(size=(2, 52)) * 3.0
    fees = g.integers(1, 120, size=z.shape)
    d = [0, 2, 4, 8, 12]
    coarse = None
    for size in (1, 2, 4, 8, 16):
        f = expected(z, compress(p, size), compress(q, size), fees, d)
        if coarse is None:
            np.testing.assert_allclose(np.diff(f, axis=1), 0.0, atol=1.0e-12)
        else:
            assert (f - coarse).min() > -1.0e-11
        assert np.diff(f, axis=1).min() > -1.0e-11
        coarse = f
    obs = g.integers(0, 16, size=(2, 12))
    a = likelihood(z, p, q, obs, [0, 8])
    obs[0, :] = -19
    obs[1, 8:] = 345
    np.testing.assert_array_equal(a, likelihood(z, p, q, obs, [0, 8]))
    with pytest.raises(ValueError):
        likelihood(z, p, q, obs, [4, 8])


@pytest.mark.parametrize("seed", range(24))
def test_order_optimal(seed):
    g = np.random.default_rng(seed)
    z = g.normal(size=6)
    fee = g.integers(1, 222, size=6)
    f = expected(z[None], np.ones((1, 1, 1)), np.ones((1, 1, 1)), fee[None], [0], 2, 5, 220.0)[0, 0]
    order = np.array(list(permutations(range(6))))
    for j in range(4):
        ids = np.array(list(combinations(range(6), j + 1)))
        mask = (ids[:, :, None] == np.arange(6)).any(1)
        mass = np.exp(mask @ z)
        mass /= mass.sum()
        seen = mask[:, order].transpose(1, 0, 2)
        last = (seen * np.arange(1, 7)).max(2)
        cost = (seen * fee[order].cumsum(1)[:, None]).max(2)
        best = [
            ((last <= 2) @ mass).max(),
            ((last <= 5) @ mass).max(),
            (np.exp(-cost / 220.0) @ mass).max(),
        ]
        np.testing.assert_allclose(best, f[:, j], rtol=1.0e-11, atol=1.0e-12)


def test_errors():
    z = np.zeros((1, 8))
    f = np.ones((1, 3, 2)) * 0.5
    w = np.ones_like(z)
    for inputs in [
        (f, f, [4]),
        (f, f, [-1]),
        (f, f * 2, [2]),
        (f, f * 0, [2]),
        (f, f, [1.5]),
        (f, f * np.nan, [0]),
    ]:
        p, q, d = inputs
        with pytest.raises(ValueError):
            expected(z, p, q, w, d, 2, 7)
    with pytest.raises(ValueError):
        compress(f, 3)
