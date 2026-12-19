from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from src.cube_budget import allocate, first, upgrades
from src.cube_exact import as_fraction, build, extra, one, verify


@pytest.mark.parametrize("seed", range(40))
def test_exact_costs_against_every_plan(seed):
    rng = np.random.default_rng(seed)
    bill = rng.integers(0, 9, (5, 3))
    allowed = rng.random(bill.shape) < 0.6
    allowed[:, 1] = True
    grades = np.array(
        [[F(int(rng.integers(-4, 5)), int(rng.integers(1, 4))) for _ in row] for row in bill]
    )
    if seed % 2:
        grades = grades.astype(float)
    expected = []
    for p in product(range(3), repeat=len(bill)):
        if all(allowed[i, j] for i, j in enumerate(p)):
            f = sum(int(bill[i, j]) for i, j in enumerate(p))
            v = sum(as_fraction(grades[i, j]) for i, j in enumerate(p))
            expected.append((-v, f, p))
    frontier = build(bill, grades, 40, allowed)
    for cap in range(41):
        actual = frontier.choose(cap)
        floor = min(r[1] for r in expected)
        best = min(r for r in expected if r[1] <= max(cap, floor))
        assert (-actual.utility, actual.paid, tuple(actual.index)) == best
        target = F(cap - 20, 7)
        feasible = [(p, v, j) for v, p, j in expected if p <= max(cap, floor) and -v >= target]
        if feasible:
            check = frontier.choose(cap, target)
            assert (check.paid, -check.utility, tuple(check.index)) == min(feasible)
        else:
            with pytest.raises(ValueError):
                frontier.choose(cap, target)
        comp = allocate(bill, grades, cap, allowed)
        assert abs(verify(actual, comp, grades)["exact_delta"]) <= 1e-12


def test_rounding_can_hide_a_real_improvement():
    # binary64 addition rounds away a real but tiny positive utility
    bill = np.array([[1, 1], [1, 2]])
    gain = np.array([[1.0, 0.5], [0.0, 2.0**-54]])
    rounded = allocate(bill, gain, 3)
    proof = build(bill, gain, 3).choose()
    assert rounded.paid == 2 and proof.paid == 3
    assert proof.utility == 1 + F(1, 2**54)
    assert verify(proof, rounded, gain)["exact_delta"] == 2.0**-54


@pytest.mark.parametrize("seed", range(24))
def test_replacement_cost_admissibility_and_exact_abstention(seed):
    rng = np.random.default_rng(seed)
    money = rng.integers(60, 200, (15, 16))
    money[:, 15] = 330
    scores = rng.normal(size=money.shape)
    abstain = rng.random(len(money)) < 0.5
    gold = one(money, scores).choose(int(money[:, 15].sum()) * 35 // 100)
    check = first(money, scores, 35)
    assert gold.paid == check.paid and np.all(gold.index == check.index)
    for flags in (None, abstain):
        front = extra(money, gold, scores, flags)
        for pct in (35, 40, 60, 70, 80, 100):
            allowance = max(0, int(money[:, 15].sum()) * pct // 100 - gold.paid)
            actual = front.choose(allowance)
            reference = upgrades(money, gold, scores, pct, flags)
            assert actual.paid == reference.paid
            assert np.all(actual.index & gold.index == gold.index)
            if flags is not None:
                assert np.all((actual.index == gold.index) | ((actual.index == 15) & flags))
                assert actual.utility == (actual.index != gold.index).sum()
            else:
                assert np.all(actual.index == reference.index)


def test_too_little_money_and_bad_settings():
    with pytest.raises(ValueError):
        build([[2, 1]], [[0, 1]], 5, [[False, False]])
    low = build([[7, 7, 10]], [[-2, -3, 0]], 1)
    assert low.choose().cap == low.choose().paid == 7
    assert low.choose().utility == -2
    with pytest.raises(ValueError):
        low.choose(2)
    with pytest.raises(ValueError):
        low.choose(1, -1)
    with pytest.raises(ValueError):
        one([[1, 2]], [[1, 2]])
    with pytest.raises(TypeError):
        as_fraction("1")
