import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from src.admission_proof import certificate
from src.frontier import fixed, upper


@pytest.mark.parametrize("seed", range(121))
def test_best_mixture(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 44)
    x = rng.integers(0, 20, (1, n)).astype("d")
    y = rng.integers(-20, 25, (1, n)).astype("d")
    if seed % 2:
        x *= 1.53
        y += rng.normal(0, 1e-5, y.shape)
    caps = np.array([[x.min(), rng.uniform(x.min(), x.max() + 1), x.max() + 0.5]])
    v, low, r, w = upper(x, y, caps)
    for k, target in enumerate(caps[0]):
        mix = np.zeros(n)
        mix[low[0, k]] += 1 - w[0, k]
        mix[r[0, k]] += w[0, k]
        assert mix.min() >= 0 and abs(mix.sum() - 1) < 1e-12
        assert (mix * x[0]).sum() <= target + 1e-12
        assert (mix * y[0]).sum() == pytest.approx(v[0, k], abs=1e-12)
        a = linprog(-y[0], x, [target], np.ones_like(x), [1.0], method="highs")
        assert a.success
        assert abs(v[0, k] + a.fun) < 1e-7


@pytest.mark.parametrize("seed", range(95))
def test_static(seed):
    g = np.random.default_rng(seed)
    n, k = 3, g.integers(8, 50)
    x = g.integers(-2, 3, (n, k)).astype("d")
    c = g.integers(1, 15, x.shape, dtype="i")
    h = 1 << g.integers(0, 4, x.shape)
    levels = [1, 10, 14, 30, 42, 45]
    width = int(g.integers(1, k + 1))
    w, b = fixed(x, c, h, levels, width)
    order = np.argsort(-x, axis=1, kind="stable")
    for i, j in itertools.product(range(n), range(width + len(levels))):
        cap = levels[-1] if j < width else levels[j - width]
        limit = j + 1 if j < width else width
        t = 0
        mask = 0
        for a in order[i, :limit]:
            if t + c[i, a] > cap:
                break
            t += c[i, a]
            mask |= h[i, a]
        assert (w[i, j], b[i, j]) == (t, mask)
    alt = certificate(c, np.ones((n, 1), "i"), x, x, x, levels, False).show
    assert np.array_equal(w[:, -len(levels) :], (c[:, None, :] * alt).sum(2))
    assert np.array_equal(b[:, -len(levels) :], np.bitwise_or.reduce(h[:, None, :] * alt, 2))


def test_guard():
    with pytest.raises(ValueError):
        upper([[2]], [[1]], [[1]])
    with pytest.raises(ValueError):
        upper([[0]], [[np.nan]], [[0]])
    with pytest.raises(ValueError):
        fixed([[1]], [[0]], [[0]], [1], 1)
    with pytest.raises(ValueError):
        fixed([[1]], [[1]], [[0]], [2, 1], 1)
    y = upper([[0, 1, 1, 2], [0, 2, 2, 3]], [[0, 1, 2, 1], [0, 3, -1, 2]], [[0, 1, 2], [0, 1, 3]])
    assert np.allclose(y.value, [[0, 2, 2], [0, 1.5, 3]])
