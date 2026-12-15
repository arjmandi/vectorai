import numpy as np
import pytest
from scipy.optimize import linprog

from src.quality_cost import envelope, observed, prices


@pytest.mark.parametrize("seed", range(84))
def test_lagrangian_against_large_primal(seed):
    g = np.random.default_rng(seed)
    n, m, d = g.integers(1, 22), g.integers(2, 8), g.integers(1, 5)
    x = g.uniform(size=(n, m, d))
    cost = g.random(size=(n, m))
    target = x[:, 0].mean(0) - 0.02
    a = envelope(x, cost, target)
    b = envelope(x, cost, target, "static")
    true = linprog(
        cost.ravel() / n,
        A_ub=-x.reshape(-1, d).T / n,
        b_ub=-target,
        A_eq=np.repeat(np.eye(n), m, axis=1),
        b_eq=np.ones(n),
    )
    assert true.success
    assert a.lower - 1e-8 <= true.fun <= a.upper + 1e-8
    assert a.upper - a.lower < 2e-8
    assert b.lower >= a.lower - 1e-8
    assert (a.achieved >= target - 1e-8).all()
    assert a.probability @ cost[np.arange(n), a.support].mean(1) == pytest.approx(a.upper)
    assert prices(x, cost, target, g.random(d))[0] <= true.fun + 1e-9
    assert (b.support == b.support[:, :1]).all()


def test_subset_and_charged_actions():
    p = np.array([[[1, 1], [1, 1]], [[0, 0], [1, 1]]])
    x, t = observed(p, 1, np.array([False, True]))
    assert np.array_equal(t, [1, 1, 1])
    cost = np.array([[0, 8], [0, 1]])
    assert envelope(x, cost, t).upper == pytest.approx(0.5)
    assert envelope(x, cost, t, "static").upper == pytest.approx(4.5)
    with pytest.raises(ValueError):
        envelope(x, cost, [1, 1, 4])
    with pytest.raises(ValueError):
        envelope(x, cost - 1, t)
    with pytest.raises(ValueError):
        observed(p, 1, np.zeros(2, bool))
    with pytest.raises(ValueError):
        prices(x, cost, t, np.array([-1, 1, 1]))
