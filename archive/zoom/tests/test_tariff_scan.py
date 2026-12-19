from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.tariff import CAP, EXIT, REACH, steps
from src.tariff_scan import COMPARE, empty, event, extrema, hindsight, hull


def test_cheapest_switch_inside_an_interval_and_one_sided_discontinuity():
    table, state = empty()
    for k in COMPARE:
        event(table, state, k, [], [(3, 9) if k == "fixed" else (9, 3)])
    event(table, state, "lower", [], [(1, 2)])
    event(table, state, "adaptive", [Fraction(2)], [(3, 3), (8, 2)])
    out = extrema(table, state)
    best = next(v for v in out if v["method"] == "cheapest" and v["extreme"] == "max")
    assert best["price"] == "1"
    assert best["side"] == "inside"
    assert best["ratio"] == 2
    further = next(v for v in out if v["method"] == "further" and v["extreme"] == "max")
    assert further["ratio"] == 3


def test_jump_changes_optimum_at_left_limit():
    table, state = empty()
    for k in COMPARE:
        event(table, state, k, [], [(1, 9)])
    event(table, state, "lower", [], [(1, 1)])
    event(table, state, "adaptive", [Fraction(2, 7)], [(3, 3), (8, 30)])
    a = next(
        v for v in extrema(table, state) if v["method"] == "cheapest" and v["extreme"] == "max"
    )
    assert a["price"] == "2/7"
    assert a["side"] == "left"


@pytest.mark.parametrize("seed", range(19))
def test_dense_line_scan(seed):
    rng = np.random.default_rng(seed)
    data = rng.integers(1, 100, size=(100, 2))
    ans = hull(data)
    for x in [Fraction(j, 4) for j in range(32)] + list(steps(ans)):

        def f(a, x=x):
            return int(a[0]) + int(a[1]) * x

        assert min(map(f, ans)) == min(map(f, data))


@pytest.mark.parametrize("actual", range(8))
def test_hindsight_for_each_response(actual):
    rng = np.random.default_rng(515)
    given = np.tile(np.arange(32, dtype=int), (1, 8, 1))
    for order in given[0]:
        order[[7, 15, 30, 31]] += 32 * rng.integers(4, size=4)
    words = rng.integers(1, 501, (1, 512))
    cost = np.array([[101, 37, 77]])
    frontier, base = hindsight(given, cost, words, np.array([actual]))
    cand = []
    for when in product(range(4), repeat=3):
        paid = sum(cost[0, i] * REACH[d] for i, d in enumerate(when) if d < 3)
        visible = set()
        price = 0
        for t, depth in enumerate((8, 16, 32)):
            for m in range(8):
                if all(t < d or (m >> j) & 1 == (actual >> j) & 1 for j, d in enumerate(when)):
                    visible.update(given[0, m, :depth])
            if len(visible) > CAP[t]:
                break
            price += EXIT[t] * sum(words[0, j] for j in visible)
        else:
            cand.append((paid, price))
    assert min(v[1] for v in cand) == base[0]
    assert frontier[0] == hull(cand)
