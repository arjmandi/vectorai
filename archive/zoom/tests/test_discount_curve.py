from itertools import product

import numpy as np
import pytest

from src.discount_curve import compress, discounts, expected, net_value, posterior


def brute(p, a, b, start, width, k):
    total = 0.0
    # Enumerate both the unknown address and every possible ordered reply.
    for pattern in product(range(a.shape[-1]), repeat=width - start):
        likelihood = np.ones_like(p)
        for i in range(len(p)):
            for j, reply in enumerate(pattern, start=start):
                likelihood[i] *= (b if i == j else a)[j, reply]
        z = p * likelihood
        total += np.sort(z[:-1])[::-1][:k] @ discounts(k)[: min(k, len(z) - 1)]
    return total


@pytest.mark.parametrize("seed", range(200))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 8))
    k = int(rng.integers(1, n + 3))
    start = int(rng.integers(0, n + 1))
    w = np.arange(start, n + 1)
    p = rng.dirichlet(np.ones(n + 1))
    a, b = rng.dirichlet(np.ones(3), size=(2, n))
    if seed % 3 == 0:
        b[:] = a
    if seed % 4 == 0:
        b[:] = 0
        b[:, 0] = 1
    if seed % 5 == 1:
        p[:] = 1 / (n + 1)
    if seed % 11 == 0:
        a[:] = [0.5, 0.5, 0]
        b[:] = [0.25, 0.75, 0]
    v = expected(p[None], a, b, w, start, k)[0]
    y = np.array([brute(p, a, b, start, t, k) for t in w])
    np.testing.assert_allclose(v, y, atol=2e-14, rtol=2e-13)
    assert np.all(np.diff(v) >= -1.0e-12)


@pytest.mark.parametrize("n", [1, 2, 5, 9, 16, 32, 64, 100])
@pytest.mark.parametrize("k", [1, 2, 3, 10, 32])
def test_refinement(n, k):
    rng = np.random.default_rng(n + k)
    p = rng.dirichlet(np.ones(n + 1), size=3)
    a, b = rng.dirichlet(np.full(16, 0.05), size=(2, 3, n))
    v = net_value(p, k)
    for d in (1, 2, 4, 8, 16):
        lo, hi = compress(a, d), compress(b, d)
        nxt = expected(p, lo, hi, [n], k=k)[:, 0]
        assert np.all(nxt >= v - 1.0e-12)
        v = nxt
    assert np.all(v <= 1 - p[:, -1] + 1.0e-12)
    z = posterior(p, a, b, np.argmax(a, axis=-1))
    assert np.isfinite(z).all()


@pytest.mark.parametrize("seed", range(35))
def test_tower(seed):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(12), size=5)
    a, b = rng.dirichlet(np.ones(6), size=(2, 5, 11))
    v = expected(p, a, b, [1, 3, 10, 11])
    total = np.zeros_like(v)
    parts = np.zeros_like(p)
    for h in range(6):
        w = a[:, 0, h] * (1 - p[:, 0]) + b[:, 0, h] * p[:, 0]
        m = np.full((5, 1), h)
        z = posterior(p, a, b, m)
        total += expected(z, a, b, [1, 3, 10, 11], start=1) * w[:, None]
        parts += z * w[:, None]
        q = posterior(p, a, b, m, 2**32)
        np.testing.assert_allclose(z, q, rtol=5.0e-8, atol=1.0e-13)
    np.testing.assert_allclose(total, v, atol=1.0e-13)
    np.testing.assert_allclose(parts, p, atol=1.0e-13)


def test_errors():
    p = [[0.5, 0.25, 0.25]]
    with pytest.raises(ValueError):
        posterior(p, [0.0, 1.0], [0.5, 0.5], [[0, 0]])
    with pytest.raises(ValueError):
        expected(p, [1.0], [1.0], [3])
    with pytest.raises(ValueError):
        expected([[1.0, 1.0, 0.0]], [1.0], [1.0], [1])
    with pytest.raises(ValueError):
        posterior(p, [1.0], [1.0], [[1]])
    with pytest.raises(ValueError):
        posterior(p, [1.0], [1.0], [[0, 0, 0]])
    with pytest.raises(ValueError):
        compress([1.0, 2.0, 3.0], 2)
    with pytest.raises(ValueError):
        posterior([[1.0, 0.0]], [0.5, 0.5], [0.0, 1.0], [[0]])
    with pytest.raises(ValueError):
        posterior([[1.0, 0.0]], [0.5, 0.5], [0.0, 1.0], [[0]], 2)


@pytest.mark.parametrize("seed", range(56))
def test_off_support(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 5
    k = 1 + seed % 3
    a, b = rng.dirichlet(np.ones(3), size=(2, n))
    a[:, 0] = 0
    a /= a.sum(1, keepdims=True)
    p = rng.dirichlet(np.ones(n + 1))
    v = expected(p[None], a, b, np.arange(n + 1), k=k)
    y = [brute(p, a, b, 0, j, k) for j in range(n + 1)]
    np.testing.assert_allclose(v[0], y, atol=1.0e-14)
    for i in range(n):
        obs = np.ones((1, n), "i")
        obs[0, i] = 0
        z = posterior(p[None], a, b, obs)
        assert z[0, i] == 1
        np.testing.assert_array_equal(z, posterior(p[None], a, b, obs, 5))
