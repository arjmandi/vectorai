from functools import lru_cache

import numpy as np

from experiments.crocus_check import finite
from src.crocus import UNITS, actual, price, words
from src.crocus_orders import ORD_ID, ORDERS, OUTCOMES, Six, signature


def task():
    frames = (((0, 1),), ((0, 2),), ((0, 3),), ((2, 3),), ((0, 1), (2, 3)), ((0, 1), (1, 3)))
    truth = [((1, 2),), ((1, 3),), ((2, 3),), ()]
    m = {signature(frames, ex): j + 1 for j, ex in enumerate(truth)}
    obj = Six(frames, m)
    _, worlds, _, _, _ = finite(3)
    all_truth = {signature(frames, t): t for t in worlds}
    assert sorted(all_truth) == list(obj.worlds)
    return obj, all_truth


def test_dynamic_minimum_equals_independent_recursion():
    obj, support = task()

    @lru_cache(None)
    def optimum(live, h):
        if len(set(OUTCOMES[i] for i in live)) == 1:
            return (0, 0)
        costs = []
        for j, q in enumerate(obj.frames):
            a = tuple(z for z in live if z >> j & 1)
            b = tuple(z for z in live if not z >> j & 1)
            if a and b:
                resident = tuple(
                    r
                    for r in q
                    if not any(
                        all(not z >> col & 1 for z in live) and actual((r,), frame)
                        for col, frame in enumerate(obj.frames)
                    )
                )
                w = price(1, words(resident))[h]
                av = optimum(a, h)
                bv = optimum(b, h)
                costs.append(
                    (
                        av[0] + bv[0] + w * sum(obj.mass.get(z, 0) for z in live),
                        av[1] + bv[1] + w * len(live),
                    )
                )
        return min(costs)

    plans = obj.plans()
    for i, k in enumerate(UNITS):
        assert plans["adaptive_" + k][:2] == optimum(obj.worlds, i)
        w = u = 0
        for z, t in support.items():
            visit = obj.run("adaptive_" + k, lambda q, t=t: actual(t, q))
            assert visit.delta == OUTCOMES[z]
            w += obj.mass.get(z, 0) * visit.prices[i]
            u += visit.prices[i]
        assert (w, u) == plans["adaptive_" + k][:2]


def test_all_720_orders_on_each_possible_world():
    obj, support = task()
    totals = np.zeros((720, 3, 2), dtype="i8")
    for z, t in support.items():
        table = obj.retrospective(z)
        for i, order in enumerate(ORDERS):
            v = obj.run("fixed", lambda q, t=t: actual(t, q), order)
            assert v.delta == OUTCOMES[z]
            assert tuple(table[i]) == (v.count, v.words)
            totals[i, :, 0] += obj.mass.get(z, 0) * np.array(v.prices)
            totals[i, :, 1] += v.prices
    plans = obj.plans()
    for i, k in enumerate(UNITS):
        best = min((*row, ORDERS[j]) for j, row in enumerate(totals[:, i]))
        assert best == plans["ordered_" + k]
        assert ORD_ID[best[2]] >= 0


def test_equal_outputs_cost_zero_including_empty_screens():
    both = ((), ((0, 1),), ((0, 2), (3, 5)))
    o = Six(both + both, {0: 2})
    assert o.run("adaptive_calls", lambda x: 1 / 0).prices == (0, 0, 0)
    assert np.all(o.retrospective(0) == 0)
    assert o.plans()["uniform_words"][0] == 0
