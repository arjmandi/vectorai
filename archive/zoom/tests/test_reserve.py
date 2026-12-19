import numpy as np
import pytest

from src.reserve import EPS, Balance, forest, labels, residual
from src.snell import Loss
from src.snell import forest as signed
from tests.test_snell_model import sample


@pytest.mark.parametrize("seed", range(10))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n, m = 16, 5
    future = np.maximum(0, rng.normal(size=(n, m)))
    a = rng.exponential(size=n)
    mass = rng.random(n) + 0.1
    mass /= mass.sum()
    fees = rng.uniform(0.25, 1.5, (n, m + 1))
    first = Balance(a, future, False, fees)
    log = Balance(a, future, True, fees)
    point = first.constant(mass)
    assert abs(np.exp(log.constant(mass)) - point) < 2e-12
    eps = Balance(a + EPS, future, True, fees)
    revised = np.exp(eps.constant(mass))
    assert 0 < revised - point <= EPS / fees[:, 0].min() + 1e-11
    for v in (first, log):
        z = rng.uniform(-1, 1, n)
        g, h = v.gradient(z)
        step = 1e-6
        assert np.max(np.abs((v.values(z + step) - v.values(z - step)) / (2 * step) - g)) < 1e-7
        assert (
            np.max(np.abs((v.gradient(z + step)[0] - v.gradient(z - step)[0]) / (2 * step) - h))
            < 1e-7
        )
    late = rng.random(n)
    older = Loss(a - late, future, fees)
    for z in (0.0, 0.2, 1.37):
        gap = older.gradient(z)[0] - first.gradient(z)[0]
        assert np.allclose(gap, late - (first.a * fees[:, 1:]).sum(1))


@pytest.mark.parametrize("seed", range(10))
def test_trees(seed):
    rng = np.random.default_rng(seed)
    n, m = 16, 5
    group = np.array([np.arange(n) // (2**j) for j in reversed(range(m))]).T
    mass = rng.random(n)
    mass /= mass.sum()
    c = np.column_stack([rng.uniform(0.2, 2, n)[g] for g in group.T])
    d = np.column_stack((rng.integers(0, 4, (n, m)), np.zeros(n)))
    y = -np.diff(d, axis=1)
    oracle, err = signed(y, group, mass, c)
    balance = forest(d, group, mass, c)
    np.testing.assert_allclose(oracle, balance, atol=2e-12)
    z = np.column_stack([rng.uniform(0.001, 2, n)[g] for g in group.T])
    _, defect = signed(y, group, mass, c, z)
    for proposal, result in ((oracle, err), (z, defect)):
        v = np.c_[residual(d[:, :-1], proposal, c), np.zeros(n)]
        for j in range(m):
            for state in np.unique(group[:, j]):
                rows = group[:, j] == state
                expected = np.average(v[rows, j] - v[rows, j + 1], weights=mass[rows])
                assert np.allclose(result[rows, j], expected, atol=1e-12)


def test_wrong_forecast():
    assert Balance([1], [[0.2]]).constant() == 0.8
    assert np.isclose(Loss([0], [[0.2]]).constant(), 0.1)
    assert Balance([0], [[0.2]]).constant() == 0
    with pytest.raises(ValueError):
        Balance([0], [[0.2]], True)
    with pytest.raises(ValueError):
        Balance([-1], [[0.2]])


def test_targets():
    _, _, d, _ = sample()
    for key in ("teacher", "protect", "source"):
        z = labels(d, "raw_" + key, 3)
        assert np.min(z) >= 0
        assert np.allclose(z + EPS, labels(d, "whole_" + key, 3))
        assert np.allclose(z + EPS, labels(d, "divide_" + key, 3) * np.arange(8, 0, -1))
        assert np.array_equal(z + EPS, labels(d, "log_" + key, 3))
