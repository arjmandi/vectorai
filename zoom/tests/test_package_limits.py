import numpy as np
import pytest

from src.package_limits import measure, refine
from src.package_orders import law, solve


@pytest.mark.parametrize("seed", range(125))
def test_pair_mass_and_bounds(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(5, 13)
    m = rng.integers(3, n + 1)
    q = 3
    x = rng.normal(size=(q, n))
    a = rng.normal(size=(q, n, n))
    y = (a + a.transpose(0, 2, 1)) * 0.5
    alpha = rng.random()
    coverage = [0.0, 0.5, 1.0][seed % 3]
    temp = rng.random() + 0.2
    prior = np.abs(rng.normal(size=(q, 4)))
    if seed % 4 == 0:
        prior[:, seed // 4 % 4] = 0.0
    prior /= prior.sum(1, keepdims=True)
    obj = measure(x, y, alpha, temp, prior)
    base = law(x, y, alpha, temp, prior)
    ids = np.argsort(rng.normal(size=(q, n)), axis=1)
    np.testing.assert_allclose(obj.dist.fractional, base.fractional, atol=1.0e-12)
    np.testing.assert_allclose(obj.dist.constants, base.constants, atol=1.0e-12)
    np.testing.assert_allclose(obj.dist.marked, base.marked, atol=1.0e-12)
    np.testing.assert_allclose(obj.single + obj.pair[:, 0].sum(2), base.marked, atol=1.0e-12)
    np.testing.assert_allclose(obj.single + obj.pair[:, 1].sum(2), base.fractional, atol=1.0e-12)
    outer = solve(x, y, base, alpha, temp, ids, coverage)
    inner = solve(x, y, obj.dist, alpha, temp, ids[:, :m], coverage)
    limit = refine(inner, obj, ids[:, :m], range(1, m + 1), coverage)
    assert (limit <= inner.upper + 1.0e-11).all()
    assert (limit >= outer.best[:, : m + 1] - 1.0e-11).all()
    np.testing.assert_allclose(limit[:, 1], outer.best[:, 1], atol=1.0e-12)
    assert np.array_equal(obj.rows(np.array([1])).single, obj.single[1:2])


def test_domain():
    s = np.zeros((1, 5))
    a = np.ones((1, 5, 5))
    with pytest.raises(ValueError):
        measure(s, a, 1.0, 0.1, [0.1, 0.2])
    with pytest.raises(ValueError):
        measure(s, a, 1.0, 0.0)
    a[0, 0, 1] = 0.5
    with pytest.raises(ValueError):
        measure(s, a, 1.0, 0.5)
