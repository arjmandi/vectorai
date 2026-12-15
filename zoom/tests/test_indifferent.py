"""Stable choices through exchange symmetry, never through an epsilon tie."""

import numpy as np
import pytest

from src.indifferent import representatives, restore
from src.tolerance import solve


@pytest.mark.parametrize("seed", range(40))
def test_exact_symmetry(seed):
    rng = np.random.default_rng(seed)
    n, m, k = 5, 11, 7
    a = rng.integers(1, 6, (n, m))
    u = rng.integers(0, 3, (n, m)) * 0.13
    a[:, 3] = a[:, 2]
    u[:, 3] = u[:, 2]
    idx = representatives(a, u, k)
    v = solve(a, u, 6, k, "dominance")[0]
    saved = restore(v, idx)
    for i in range(n):
        for j in range(k):
            assert idx[i, j] == next(
                t for t in range(k) if (a[i, t], u[i, t]) == (a[i, j], u[i, j])
            )
    assert np.array_equal(saved[:, 2], saved[:, 3])
    np.testing.assert_allclose(saved, v, atol=1.0e-15, rtol=0.0)
    assert np.array_equal(restore(saved, idx), saved)


def test_one_ulp_and_cost():
    u = np.array([[1.0, np.nextafter(1.0, 2.0), 1.0, 1.0, -0.0, 0.0]])
    c = np.array([[1, 1, 1, 2, 2, 2]])
    idx = representatives(c, u, 6)
    assert idx.tolist() == [[0, 1, 0, 3, 4, 4]]
    assert representatives(c, u, 1).tolist() == [[0]]
    with pytest.raises(ValueError):
        representatives(c, u, 7)
    with pytest.raises(ValueError):
        representatives(c, np.full_like(u, np.inf), 2)
    for bad in ([[1, 0]], [[0, -1]], [[0, 0, 1]], [[0, 0, 0]], [[0, 0.0]]):
        with pytest.raises(ValueError):
            restore(np.zeros((1, 2, 2)), bad)
    with pytest.raises(ValueError):
        restore(np.zeros((1, 3, 2)), [[0, 0, 1]])
