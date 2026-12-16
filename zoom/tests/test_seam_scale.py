import numpy as np
import pytest

from experiments.seam_scale import table
from src.seam_scale import basis, bounds, evaluate, explicit


@pytest.mark.parametrize(
    "n,m", [(2, 1), (3, 3), (7, 5), (12, 4), (12, 6), (32, 1), (32, 31), (80, 80)]
)
@pytest.mark.parametrize("p", [0.01, 0.5, 0.999])
def test_construct(n, m, p):
    u = basis(n, m - 1)
    assert np.allclose(u.T @ u, np.eye(m - 1))
    assert np.allclose(u.sum(0), 0)
    assert np.allclose((u * u).sum(1), (m - 1) / n)
    q, k, v, j, w = explicit(n, m, p)
    full, y = evaluate(q, k, v)
    short, z = evaluate(q, j, w)
    assert np.allclose(full, 1.0)
    assert np.allclose(short, 1.0)
    assert np.allclose(np.linalg.norm(y - z, axis=-1), bounds(n, m, p)[1], atol=1e-12)
    assert np.allclose(z, 1 / n + (y - 1 / n) @ u @ u.T)


def test_wrong():
    for args in [(3, 2, 0.4), (1, 1, 0.4), (16, 17, 0.4), (4, 2, 1), (4, 2, -1), (4, 0, 0.5)]:
        with pytest.raises(ValueError):
            bounds(*args)
    with pytest.raises(ValueError):
        explicit(2**30, 1, 0.4)


@pytest.mark.parametrize("n", [2**10, 2**20, 2**30])
def test_quotas(n):
    rec = table(n, n - 1, False)
    k = rec["minimum_response"]
    assert rec["restricted"] > 0.5
    assert bounds(n, k, 0.99)[1] <= 0.01 < bounds(n, k - 1, 0.99)[1]
    assert rec["observed"] == ""
