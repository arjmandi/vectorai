from fractions import Fraction

import numpy as np
import pytest

from src.conduit_bench import ALL
from src.conduit_policy import MAIN
from src.squadshifts_bench import alternatives, audit_minimum, fit, frontier, problem, safety
from src.squadshifts_grade import weights
from src.squadshifts_rules import DEPTH, INDEX
from src.yardstick import BASE


def test_sum_above_machine_word():
    t = np.zeros((len(ALL), 7), dtype=np.int64)
    t[DEPTH >= 1, 0] = 10000 * BASE
    t[DEPTH >= 1, 2] = 10000
    t[DEPTH >= 1, 3] = 10000 * BASE
    t[DEPTH >= 1, 5] = 10000 * BASE
    t[INDEX, 0] = 10000 * BASE
    task, baseline = problem([t, t, t, t], [40000] * 4)
    assert set(baseline.values()) == {1}
    r = fit("combined", task)
    cost, row, shares = audit_minimum("combined", task, r)
    assert cost == Fraction(99, 100)
    assert sum(x["share"] for x in shares) == 1
    assert row["hard_delta"] == -0.01
    r["prices"] = [[0, 1]] * 4
    with pytest.raises(ValueError):
        audit_minimum("combined", task, r)


def test_dominance_with_ties():
    x = np.array([[1, 1, 1, 0, 2], [2, 1, 2, 0, 0]], float)
    j, use = alternatives(x, np.arange(5))
    assert j == 0
    assert list(use) == [0, 4]


@pytest.mark.parametrize("size", [[1, 8], [5, 11, 7, 9], [50]])
def test_all_draws_equal_unpruned(size):
    n = sum(size)
    rng = np.random.default_rng(42)
    a = rng.integers(0, 7, (n, len(ALL))).astype(float)
    a[:, 200:2400] = a[:, 2:3]
    a[:, 4000:4200] = 0
    c = np.full((n, 4), 7)
    w = weights(size, 26).astype(float)
    (_, names, f, _), rows = frontier("fresh", a, c, w, block=51)
    brute = w @ a / (7 * n)
    for k in range(9):
        np.testing.assert_array_equal(f[:, k], brute[:, DEPTH == k].max(1))
        assert brute[0, ALL.index(names[k])] == f[0, k]
        assert rows[k]["tested"] <= rows[k]["entries"]


def test_safety_requires_all_parts():
    t = {"method": MAIN, "panel": "a"}
    decision = [dict(**t, worst_work=1, reads=1, strong_quality=1, quality=1)]
    competitor = [dict(**t, estimate=0.1, lo=0.01, hi=0.2)]
    index = {("a", MAIN): dict(n=100, total_reads=100, eligible=1, proposals=100)}

    def ok(count=10000, rate=Fraction(2)):
        x = list(safety("a", decision, competitor, index, rate, rate, 10000, count))[0]
        return x["passed"]

    assert ok()
    assert not ok(9999)
    assert not ok(rate=Fraction(19999, 10000))
    decision[0]["strong_quality"] = 0
    assert not ok()
    decision[0]["strong_quality"] = 1
    competitor[0]["lo"] = 0
    assert not ok()
    competitor[0]["lo"] = 0.01
    index["a", MAIN]["proposals"] = 101
    assert not ok()
