from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from src.channel_polish import optimize
from src.menu_bound import Problem, check


@pytest.mark.parametrize("seed", range(121))
def test_pivots(seed):
    rng = np.random.default_rng(seed + 220597)
    k = 1 + seed % 5
    n = 2 + seed % 8
    groups = []
    for _ in range(n):
        group = [tuple([20] + [0] * k)]
        for _ in range(4):
            group.append(tuple([int(rng.integers(1, 21)), *rng.integers(-2, 7, k).tolist()]))
        groups.append(group)
    task = Problem(groups, tuple(rng.integers(0, 6, k).tolist()))
    start = [{0: Fraction(1)} for _ in range(n)]
    final, w, p, _ = optimize(task, start)
    assert check(task, w, p).exact and final.exact
    costs = np.vstack(groups)
    generic = linprog(
        costs[:, 0],
        costs[:, 1:].T,
        task.budget,
        np.repeat(np.eye(n), 5, axis=1),
        np.ones(n),
        method="highs-ds",
    )
    assert generic.success and np.isclose(generic.fun, float(final.high))
    assert final.high <= n * 20


def test_tiny_gap():
    n = 2**95
    task = Problem([[(n, n + 1), (2 * n, 0)], [(n, n), (2 * n, 0)]], (n,))
    start = [{0: Fraction(n, n + 1), 1: Fraction(1, n + 1)}, {1: Fraction(1)}]
    proof, weights, _, steps = optimize(task, start)
    assert proof.low == proof.high == 3 * n and steps > 0
    assert weights == [{1: Fraction(1)}, {0: Fraction(1)}]
    with pytest.raises(ArithmeticError):
        optimize(task, start, 0)
    with pytest.raises(ValueError):
        optimize(task, start[:1])
