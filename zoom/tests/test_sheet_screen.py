from itertools import product

import numpy as np
import pytest

from src.claim_sheet import Topics


@pytest.mark.parametrize("seed", range(200))
def test_forced_budget_maxima_and_joint_pruning(seed):
    rng = np.random.default_rng(seed + 2127)
    n = 1 + seed % 10
    k = 1 + int(rng.integers(10))
    p = rng.random((n, k)) * 0.8
    q = p + (1 - p) * rng.random((n, k))
    if seed % 3 == 0:
        q = p
    if seed % 6 == 0:
        p[:] = 0
    cost = rng.integers(1, 9, n)
    w = rng.integers(0, 12, k) * 0.1
    locks = rng.choice((-1, 0, 1), p=(0.12, 0.76, 0.12), size=n)
    cap = int(rng.integers(cost[locks == 1].sum(), cost.sum() + 2))
    t = Topics(p, q, cost)
    h = np.array(list(product([False, True], repeat=n)))
    feasible = ((h | (locks != 1)) & (~h | (locks != -1))).all(1) & (h @ cost <= cap)
    cases = h[feasible]
    values = t.gains(cases) @ w
    opt, mask = t.sensitivity(w, cap, locks)
    np.testing.assert_allclose(t.gains(mask) @ w, values.max(), atol=5.0e-13, rtol=3.0e-13)
    for i in range(n):
        for v in (0, 1):
            best = values[cases[:, i] == v].max(initial=-np.inf)
            np.testing.assert_allclose(opt[v, i], best, atol=1.0e-12)
    truth = t.value(cases, w).max()
    result = None
    for budget in (1, 5, 5000):
        result = t.optimize(
            w, cap, locks, nodes=budget, tol=1.0e-10, per_topic=seed % 2 == 1, screens=4
        )
        assert result.value <= truth + 2.0e-11 and result.upper >= truth - 2.0e-11
        assert t.value(result.mask, w) == pytest.approx(result.value, abs=1.0e-12)
    assert result.gap < 2.0e-10
    assert result.value == pytest.approx(truth, abs=2.0e-10)


def test_price_and_shape_checks():
    p = np.ones((4, 2)) * 0.8
    h = Topics(p, p, [1, 2, 3, 4])
    with pytest.raises(ValueError):
        h.sensitivity([1, -1], 4)
    with pytest.raises(ValueError):
        h.sensitivity([2], 4)
    with pytest.raises(ValueError):
        h.sensitivity([1, 1], 2, [0, 0, 1, 1])
    with pytest.raises(ValueError):
        h.optimize([1, 1], 3, screens=-1)
