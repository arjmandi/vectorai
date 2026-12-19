from itertools import product

import numpy as np
import pytest

from src.guten_inspect import SCALE, Atoms, Problem, ceilings, divide, full, inspect, mass, minimum
from tests.test_guten_windows import all_plans


def one(a, b, w):
    return Atoms(np.array([[a, b]], "i4"), np.array([w], "i8"))


def options(p, j):
    return [
        one(int(k), int(k) + 1, w)
        for k in range(p.left[j], p.right[j])
        for w in set((0, int(p.cap[j])))
    ]


def assignments(p, fixed):
    menu = [(fixed[j],) if j in fixed else options(p, j) for j in range(p.count)]
    for items in product(*menu):
        yield full(items, p.n, p.widths)


def test_all_completions_include_ties():
    p = Problem([0, 2, 6], [2, 5, 8], [3, 4, 4], 8, [1, 3, 6])
    ref = [one(0, 1, 1), one(1, 4, 3), one(6, 8, 2)]
    for pattern in product([0, 1], repeat=p.count):
        fixed = {j: ref[j] for j, t in enumerate(pattern) if t}
        ans, pressure = p.upper(fixed)
        trials = list(assignments(p, fixed))
        assert max(v.total for v in trials) == ans.total
        assert any(ans.same(v) for v in trials)
        assert all(ans.same(v) for v in trials) == (not pressure.any())


def test_earlier_tie_requires_more_evidence():
    p = Problem([0, 8], [1, 9], [1, 1], 10, [2])
    items = [one(0, 1, 0), one(8, 9, 1)]
    a, pending = p.upper({1: items[1]})
    assert a.x.tolist() == [0] and pending.tolist() == [1, 0]
    assert inspect(p, items.__getitem__).order == (0, 1)
    p = Problem([0, 8], [1, 9], [1, 1], 10, [2])
    a = inspect(p, lambda j: one(0, 1, 1) if j == 0 else pytest.fail("unnecessary access"))
    assert a.order == (0,) and a.answer.x.tolist() == [0]


def test_half_integer_midpoint_and_borders():
    p = Problem([0, 4], [4, 9], [3, 2], 9, [1, 2, 4, 9])
    p.verify(0, one(0, 8, 2))
    p.verify(1, one(0, 9, 2))
    with pytest.raises(ValueError):
        p.verify(1, one(0, 8, 1))
    with pytest.raises(ValueError):
        p.verify(0, one(0, 1, 4))
    with pytest.raises(ValueError):
        p.verify(1, one(8, 10, 2))
    a = inspect(p, [one(0, 8, 2), one(0, 9, 2)].__getitem__)
    assert a.scores[-1] == 4


def test_optimistic_value_by_independent_enumeration():
    rng = np.random.default_rng(413)
    for _ in range(90):
        n = int(rng.integers(3, 10))
        a = np.array([rng.integers(n - 1) for _ in range(3)])
        b = np.array([rng.integers(i + 1, n + 1) for i in a])
        w = np.sort(rng.choice(np.arange(1, n + 1), 3, replace=False))
        cap = rng.integers(0, 5, len(a))
        p = Problem(a, b, cap, n, w)
        o, t = p.upper({})
        # Enumerate representatives first, then all possible legal plans.
        vals = []
        for assignment in product(*(range(i, j) for i, j in zip(a, b, strict=True))):
            s, g = all_plans([(j, j + 1) for j in assignment], cap, n, w, 1)
            vals.append((-int(g[0].sum()), tuple(s[0][::-1])))
        assert min(vals) == (-o.total, tuple(o.x[::-1]))
        assert t.sum() == o.total


def test_lower_bound_exact_by_subsets():
    rng = np.random.default_rng(9492)
    for _ in range(100):
        k = int(rng.integers(1, 7))
        n = 27
        a = rng.integers(0, n - 3, size=k)
        b = a + 3
        cap = rng.integers(0, 10, k)
        charges = rng.integers(1, 5, k)
        p = Problem(a, b, cap, n, [3, 7, 10])
        replies = [one(x, x + 1, rng.integers(c + 1)) for x, c in zip(a, cap, strict=True)]
        calls = []

        def get(j, calls=calls, replies=replies):
            assert j not in calls
            calls.append(j)
            return replies[j]

        choice = inspect(p, get)
        assert tuple(calls) == choice.order and len(choice.scores) == len(calls) + 1
        optimal = full(replies, n, p.widths)
        assert choice.answer.same(optimal)
        allowed = tuple(range(1, k + 1))
        prefix = inspect(p, replies.__getitem__, allowed)
        assert prefix.answer.same(optimal)
        assert prefix.order == tuple(range(len(prefix.order)))
        minimum_prefix = k + 1
        best_price = charges.sum()
        for v in product([False, True], repeat=k):
            paid = {j: replies[j] for j, u in enumerate(v) if u}
            cand, pressure = p.upper(paid)
            if not pressure.any():
                assert cand.same(optimal)
                best_price = min(best_price, charges[list(paid)].sum())
                if tuple(paid) == tuple(range(len(paid))):
                    minimum_prefix = min(minimum_prefix, len(paid))
        proof = minimum(p, replies, charges, choice.order)
        assert minimum_prefix == len(prefix.order) and proof.cost == best_price
        assert proof.initial <= proof.cost <= choice.price(charges)


def test_ceiling_and_rounding_monotone():
    assert mass([6, 100, -9999]).tolist() == [SCALE, SCALE, 0]
    assert ceilings([0, 2], 0).tolist() == mass([0, 2]).tolist()
    assert ceilings([0, 2], None).tolist() == [SCALE, SCALE]
    points = [[0, 1], [1, 2], [2, 3]]
    v = divide(points, [0.25, 0.5, 0.25], 13)
    assert v.weight.tolist() == [3, 6, 3]
    assert divide(points, [0.25, 0.5, 0.25], 1).spans.shape == (0, 2)
    with pytest.raises(ValueError):
        divide(points, [0.75, 0.5, 0.25], 20)


def test_zero_cost_and_unavailable_replies():
    p = Problem([0, 5], [2, 7], [0, 0], 7, [1, 4])
    a = inspect(p, lambda j: pytest.fail("zero mass"))
    assert a.order == () and a.answer.total == 0
    assert a.price(np.ones((2, 2), int)).tolist() == [0, 0]
    assert minimum(p, [one(0, 1, 0), one(5, 6, 0)], [1, 2], ()).cost == 0
    with pytest.raises(ValueError):
        inspect(p, lambda j: None, [1, 3])
    with pytest.raises(ValueError):
        Problem([0, 5], [2, 7], [-1, 0], 7, [1, 4])
