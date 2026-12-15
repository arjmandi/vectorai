from math import comb

import numpy as np
import pytest

from src.package_count import outside_counts, sum_largest
from src.package_orders import law, solve


@pytest.mark.parametrize("seed", range(125))
def test_outside(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(5, 13)
    m = rng.integers(3, n + 1)
    x = rng.normal(size=(1, n))
    a = rng.normal(size=(1, n, n))
    y = (a + a.transpose(0, 2, 1)) * 0.5
    alpha = rng.random()
    coverage = [0.0, 0.5, 1.0][seed % 3]
    temp = rng.random() + 0.2
    prior = np.abs(rng.normal(size=4))
    if seed % 4 == 0:
        prior[seed // 4 % 4] = 0.0
    prior /= prior.sum()
    base = law(x, y, alpha, temp, prior)
    ids = np.argsort(rng.normal(size=(1, n)), axis=1)
    outer = solve(x, y, base, alpha, temp, ids, coverage)
    inner = solve(x, y, base, alpha, temp, ids[:, :m], coverage)
    limit = outside_counts(
        x, y, base, ids[0, :m], alpha, temp, coverage, inner.best[0], range(1, m + 1)
    )
    assert np.all(limit >= outer.best[0, : m + 1] - 1.0e-11)
    assert np.all(limit <= 1.0 + 1.0e-10)
    if n == m:
        np.testing.assert_allclose(limit, inner.best[0])
    assert limit[1] == pytest.approx(outer.best[0, 1])


@pytest.mark.parametrize("size", [6, 9, 12])
def test_uniform_cap(size):
    x = np.zeros((1, size))
    a = np.zeros((1, size, size))
    z = law(x, a)
    m = size - 2
    cols = np.arange(m)[None]
    inside = solve(x, a, z, 0.5, 1.0, cols)
    high = outside_counts(x, a, z, cols[0], 0.5, 1.0, 0.0, inside.best[0], range(1, m + 1))
    expected = [sum(comb(i, h) / comb(size, h) for h in range(1, 5)) * 0.25 for i in range(m + 1)]
    np.testing.assert_allclose(high, expected, atol=1.0e-12)
    assert sum_largest(np.arange(20), 2) == 37.0
