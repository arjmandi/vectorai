import itertools

import numpy as np
import pytest

from src.anchor_views import FILLS, POWERS, conditional, fill, power, purchasable
from src.claim_anchor import solve
from src.claim_mask import Requirements


@pytest.mark.parametrize("seed", range(140))
def test_knapsack_bound_and_power(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 9
    p = g.uniform(1e-4, 0.75, n)
    q = p + (1 - p) * g.uniform(0.2, 0.999, n)
    a = Requirements(p, q, g.integers(1, 7, n))
    rates, w = solve(a)
    caps = np.unique([0, 5, 11, 17, 25, a.total])
    masks = np.array(list(itertools.product([False, True], repeat=n)))
    costs = masks @ a.cost
    values = a.evidence(masks)
    assert np.max(values - values[0] - masks @ (a.cost * rates)) < 1e-11
    cond = conditional(a, values)
    assert np.allclose(cond, (np.exp(values) - np.exp(values[0])) / (1 - np.exp(values[0])))
    x, h, k = purchasable(a, rates, caps)
    assert np.max(h - k) < 1e-11
    assert np.max(a.best(caps).log_mass - h) < 1e-11
    for target in FILLS:
        chosen = fill(a, rates, a.marginal(), caps, target)
        if not target.endswith("_single"):
            assert np.all(chosen[:-1] <= chosen[1:])
        assert np.all(chosen @ a.cost <= caps)
        assert np.max(a.evidence(chosen) - h) < 1e-11
        if target == "sum_single":
            assert np.array_equal(chosen, x)
    last = np.arange(a.total + 1)
    for gamma in POWERS:
        schedule = power(a, rates, gamma)
        assert np.all(np.isin(schedule.costs, last))
        assert np.allclose(a.evidence(schedule.display(schedule.costs)), schedule.log_mass)
        prices = np.r_[0, np.exp(schedule.log_price)]
        actual = values if gamma == 0 else np.exp(gamma * values)
        estimated = schedule.log_mass if gamma == 0 else np.exp(gamma * schedule.log_mass)
        one = (estimated[:, None] - schedule.costs[:, None] * prices).max(0)
        two = (actual[:, None] - costs[:, None] * prices).max(0)
        assert np.max(np.abs(one - two)) < 1e-10
        last = schedule.costs


def test_bad_keys():
    p = np.zeros(4)
    a = Requirements(p, p, np.ones(4, int))
    assert not conditional(a, [0.0, 0.0]).any()
    with pytest.raises(ValueError):
        fill(a, p, p, [1, 2], "wrong")
    with pytest.raises(ValueError):
        power(a, p, -1.0)
