from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from src.rue import CAP, TICKS, UNIT, Problem, certificate, cheapest, hull, joint, make, solve


def test_shape():
    assert hull([9, 2, 1, 1, 4, 3], [8, 2, 1, 3, 7, 5]) == [(1, 3), (3, 4), (5, 1)]
    assert hull([1, 1, 1], [-1, -1, 0]) == []
    assert hull([1, 2, 3], [1, 2, 3]) == [(3, 3)]


def test_explicit_multiconstraint_certification():
    cost = np.array([[3, 4], [4, 2], [5, 6]], "i8")
    gain = (
        np.array(
            [
                [[1, 0, 1, 0], [0, 1, 0, 0]],
                [[1, 1, 0, 0], [0, 1, 0, 0]],
                [[0, 0, 0, 0], [1, 1, 0, 1]],
            ],
            "i8",
        )
        * UNIT
    )
    p = Problem(gain, cost, np.array([2, 2, 1, 1], "i8") * UNIT).verify()
    checks = []
    for t in product((-1, 0, 1), repeat=3):
        value = np.zeros(4, "i8")
        c = 0
        for i, k in enumerate(t):
            if k >= 0:
                value += gain[i, k]
                c += cost[i, k]
        if (value >= p.need).all():
            checks.append(c)
    assert min(checks) == 11
    s = solve(p)
    assert s["necessary"] == 11
    assert min(checks) >= certificate(p, [CAP * TICKS] * 4)
    with pytest.raises(ValueError):
        certificate(p, [-1, 0, 0, 0])


def test_singles_and_joint_against_full_fractional_program():
    r = np.random.default_rng(746714)
    for _ in range(28):
        n = int(r.integers(3, 10))
        k = int(r.integers(2, 7))
        cost = r.integers(1, 13, size=(n, k))
        gain = r.integers(-4, 8, size=(n, k, 4)) * 100000
        gain[:, 0] = r.integers(2, 9, size=(n, 4)) * 100000
        p = Problem(gain, cost, gain[:, 0].sum(0) * 3 // 4).verify()

        def optimum(sub, n=n, k=k, gain=gain, cost=cost, p=p):
            A = np.vstack([np.repeat(np.eye(n), k, axis=1), -gain.reshape(-1, 4).T[sub] / UNIT])
            b = np.r_[np.ones(n), -p.need[sub] / UNIT]
            return linprog(cost.ravel(), A_ub=A, b_ub=b, method="highs").fun

        for j in range(4):
            assert float(cheapest(p, j)) == pytest.approx(optimum([j]), abs=1e-8)
        value, price, _, _ = joint(p)
        actual = optimum([0, 1, 2, 3])
        assert certificate(p, price) == value
        assert float(value) <= actual + 1e-8 and actual - float(value) < 0.003


def test_perfect_floor_and_conservative_rounding():
    d = dict(
        f1=np.zeros((100, 10)),
        source=np.zeros((100, 10), int),
        late=np.ones(100),
        hard=np.ones(100),
        cost=np.tile(np.arange(51, 59), (100, 1)),
    )
    d["f1"][:, 9] = 0.85
    d["f1"][:, 0] = 0.65
    p = make(d, 1, "calls", "perfect")
    assert Fraction(54) < cheapest(p, 0) < Fraction(55)
    assert solve(p)["necessary"] == 55
    assert solve(make(d, 1, "positions", "perfect"))["necessary"] >= 2767
    with pytest.raises(ValueError):
        cheapest(make(d, 1, "calls", "eight"), 0)
