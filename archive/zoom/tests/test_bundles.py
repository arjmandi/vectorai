from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from src.bundles import envelope, likelihood, path


def test_complementarity():
    c = np.array([[1, 2, 3], [1, 2, 3]])
    u = np.array([[0, 0.01, 1], [0, 0.31, 0.61]])
    a, b = path(c, u, [3, 3], [3, 4])
    assert envelope(c[0], u[0]) == [0, 2]
    assert b.value == 1 and b.relaxation == 1
    assert a.sizes.tolist() == [2, 1] and np.isclose(a.relaxation, 0.5)
    assert a.value == 0.01
    assert np.isclose(path(c, u, [3, 3], [4], convexify=False)[0].value, 0.61)
    with pytest.raises(ValueError):
        path(c, u, [3, 3], [1])
    with pytest.raises(ValueError):
        envelope([1, 1], [0, 1])
    with pytest.raises(ValueError):
        envelope([1, 2], [1, 0])


@pytest.mark.parametrize("seed", range(7))
def test_exact_fractional_envelope(seed):
    rng = np.random.default_rng(seed)
    n, m = 3, 5
    cost = rng.integers(1, 9, size=(n, m)).cumsum(1)
    value = rng.uniform(size=(n, m)).cumsum(1)
    budgets = range(int(cost[:, 0].sum()), int(cost[:, -1].sum()) + 1)
    results = path(cost, value, [m] * n, budgets)
    assert np.all(np.diff(np.array([r.sizes for r in results]), axis=0) >= 0)
    for x in results[::4]:
        answer = linprog(
            -value.ravel(),
            A_ub=[cost.ravel()],
            b_ub=[x.budget],
            A_eq=np.repeat(np.eye(n), m, axis=1),
            b_eq=np.ones(n),
            bounds=(0, 1),
        )
        assert answer.success and -answer.fun == pytest.approx(x.relaxation)
        assert x.cost <= x.budget and x.value <= x.relaxation + 1.0e-9


def test_completion_formula_by_enumeration():
    p = np.array([[0.91, 0.73, 0.01, 0.52]])
    idx = np.array([[0, 1, 3, 2]])
    result = likelihood(p, idx, np.ones(p.shape, bool))
    for k in range(1, 5):
        any_true = 0
        ok = 0
        hit = 0
        for seq in product((False, True), repeat=4):
            if not any(seq):
                continue
            mass = np.where(seq, p[0], 1 - p[0]).prod()
            any_true += mass
            label = np.array(seq)[idx[0]]
            ok += mass * int(not label[k:].any())
            hit += mass * int(label[:k].any())
        assert result["complete"][0, k - 1] == pytest.approx(ok / any_true)
        assert result["hit"][0, k - 1] == pytest.approx(hit / any_true)
