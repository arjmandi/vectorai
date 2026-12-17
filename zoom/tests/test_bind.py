from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.bind import LIMIT, Line, build, earned, verify


def visible(rows):
    return {i for a, b in rows for i in range(a, b)}


def enumeration(n, split, fee, spans, weights):
    # No dilation or use of the price solver. Count runs directly.
    rows = []
    for mask in range(1 << n):
        seen = {i for i in range(n) if (1 << i) & mask}
        spend = len(seen) + fee * sum(i - 1 not in seen or i in split for i in seen)
        value = sum(w for (a, b), w in zip(spans, weights, strict=True) if set(range(a, b)) <= seen)
        rows.append((seen, spend, value))
    return rows


def certify(n, split, fee, spans, weights):
    amounts = enumeration(n, split, fee, spans, weights)
    line = Line.make(split, fee)
    field = build(line, spans, weights)
    ref = build(line, spans, weights, True)
    verify(field, spans, weights)
    assert np.array_equal(ref.prices, field.prices)
    assert field.stats.visits <= field.stats.cells + field.stats.events
    assert field.stats.depth <= field.stats.limit
    rates = {Fraction(0)}
    total = 0
    for a, b, p, q in field.prices.tolist():
        total += Fraction(p * (b - a), q)
        rates.add(Fraction(p, q))
    assert total == sum(weights)
    sorted_rates = sorted(rates)
    rates.update([(u + v) / 2 for u, v in zip(sorted_rates[:-1], sorted_rates[1:], strict=True)])
    rates.add(sorted_rates[-1] + 1)
    for r in sorted(rates):
        vals = [v * r.denominator - c * r.numerator for _, c, v in amounts]
        best = max(vals)
        opts = [s for (s, _, _), v in zip(amounts, vals, strict=True) if v == best]
        assert visible(field.threshold(r)) == set.union(*opts)
        assert visible(field.threshold(r, True)) in opts
    old = set()
    for b in range(n + fee * len(split) + 3):
        views, opt = field.reveal(b)
        here = visible(views)
        assert old <= here
        old = here
        k = sum(1 << i for i in here)
        _, price, score = amounts[k]
        assert score == earned(views, spans, weights)
        assert price == line.price(views) <= b
        assert score <= max(v for _, c, v in amounts if c <= b) <= opt


@pytest.mark.parametrize("seed", range(12))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    for _ in range(14):
        n = int(rng.integers(1, 10))
        fee = int(rng.integers(5))
        split = sorted([j for j in range(1, n) if rng.random() < 0.2] + [n])
        all_options = [
            (a, b)
            for a in range(n)
            for b in range(a + 1, n + 1)
            if not any(a < c < b for c in split)
        ]
        spans = [all_options[j] for j in rng.integers(len(all_options), size=rng.integers(22))]
        weights = rng.integers(12, size=len(spans)).tolist()
        certify(n, split, fee, spans, weights)


def test_ties():
    for x, y, z in product(range(3), repeat=3):
        certify(6, [6], 2, [(0, 1), (3, 4), (1, 4)], [x, y, z])
    certify(9, [9], 7, [(0, 1), (8, 9)], [200, 201])
    certify(9, [3, 7, 9], 0, [(1, 3), (3, 5), (5, 7), (7, 8)], [2, 2, 2, 1])


def test_integer_only_and_oversize():
    step = 1 << 55
    a = build(Line.make([step * 11], 0), [(0, step), (step * 10, step * 11)], [step, step + 1])
    assert a.prices[0].tolist() == [10 * step, 11 * step, step + 1, step]
    assert a.threshold(1, True) == [(10 * step, 11 * step)]
    assert a.threshold(1) == [(0, step), (10 * step, 11 * step)]
    assert a.reveal(step) == ([(10 * step, 11 * step)], step + 1)
    assert build(Line.make([LIMIT], 0), [(0, LIMIT)], [LIMIT]).reveal(20) == ([(0, 20)], 20)
    for spans, weights in (
        ([(4, 6)], [1]),
        ([(0, 5), (6, 9)], [LIMIT, 1]),
        ([(1, 3)], [-1]),
        ([(1, 3)], [1.0]),
        ([(3, 3)], [1]),
        ([(0, 1)], []),
        ([(0, 15)], [0]),
    ):
        with pytest.raises(ValueError):
            build(Line.make([5, 12], 2), spans, weights)
    for x, y in (([5], -1), ([], 0), ([5, 4], 0), ([LIMIT], 1), ([0], 0)):
        with pytest.raises(ValueError):
            Line.make(x, y)


@pytest.mark.parametrize("n", [10, 100, 1000, 3000])
def test_cost_and_exact_separation(n):
    rng = np.random.default_rng(863246 + n)
    s = rng.integers(0, n, size=(n, 2))
    bounds = np.sort(s, axis=1)
    bounds[:, 1] += 1
    line = Line.make([n], 3)
    weights = rng.integers(1, 10**11, size=n)
    cases = [
        (bounds, weights),
        (np.column_stack((np.arange(n), np.arange(n) + 1)), weights),
        (np.array([[0, 1], [0, n], [2, n - 1], [0, 2], [1, n]]), [10**8, 2, 1, 1, 2]),
    ]
    for a, w in cases:
        field = build(line, a, w)
        slow = build(line, a, w, True)
        verify(field, a, w)
        assert np.array_equal(field.prices, slow.prices)
        assert field.stats.visits <= field.stats.cells + field.stats.events
        assert field.stats.depth <= field.stats.limit
        assert field.stats.calls == field.stats.splits * 2 + 1
        assert field.stats.terminal == field.stats.splits + 1


def test_foreign_rates():
    from dataclasses import replace

    # Both assignments exhaust all work. The second would put part of
    # a flexible job on an unnecessarily expensive cell.
    s, w = [(0, 1), (0, 2)], [1, 1]
    field = build(Line.make([2], 0), s, w)
    assert verify(field, s, w)[0] == 1
    for wrong in (
        [[0, 1, 3, 2], [1, 2, 1, 2]],
        [[0, 1, 2, 1], [1, 2, 1, 1]],
        [[0, 1, 1, 1]],
        [[0, 1, 1, 1], [0, 2, 1, 1]],
        [[0, 1, 1, 2], [1, 2, 3, 2]],
    ):
        with pytest.raises(ValueError):
            verify(replace(field, prices=np.array(wrong, "i8")), s, w)


def test_edf_preemption():
    line = Line.make([19], 0)
    s = [(i, 19 - i) for i in range(10)]
    p = [2] * 9 + [1]
    field = build(line, s, p)
    groups, pieces, peak = verify(field, s, p)
    assert groups == 1 and peak == 10 and pieces == 19
    assert np.array_equal(field.prices[:, 2:], np.ones((19, 2)))
