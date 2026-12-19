from fractions import Fraction
from functools import cache
from itertools import product

import numpy as np
import pytest

from src.tariff import (
    CAP,
    EXIT,
    GRID,
    REACH,
    Q,
    audit,
    cuts,
    decode,
    integer,
    plan,
    price,
    steps,
    winning,
)


def fake(seed, n=1):
    rng = np.random.default_rng(seed)
    given = np.tile(np.arange(32, dtype=int), (n, 8, 1))
    for book in given:
        for x in book:
            x[[6, 7, 14, 15, 29, 30, 31]] += 32 * rng.integers(3, size=7)
    prior = integer(rng.dirichlet(np.ones(8), size=n))
    costs = rng.integers(3, 385, size=(n, 3))
    lengths = rng.integers(1, 270, size=(n, 512))
    return given, prior, costs, lengths


def oracle(given, prior, price, words, quote):
    """Solve at one rational quote. The state contains no label, just possible rows and a set."""
    lists = [[frozenset(x[:d].tolist()) for x in given] for d in (8, 16, 32)]
    weights = list(map(int, words))
    mass = list(map(int, prior))
    amount = list(map(int, price))
    charge = [int(a) * quote.denominator for a in REACH]
    length = [int(a) * quote.numerator for a in EXIT]
    caps = list(map(int, CAP))
    options = frozenset(range(8))

    def due(t, union, subset):
        return length[t] * sum(
            mass[m] * sum(weights[i] for i in union - lists[t][m]) for m in subset
        )

    @cache
    def solve(t, subset, shown):
        if t == 3:
            return 0
        new = shown.union(*(lists[t][m] for m in subset))
        pay = []
        if len(new) <= caps[t]:
            pay.append(due(t, new, subset) + solve(t + 1, subset, new))
        for j in range(3):
            one = frozenset(v for v in subset if v & (1 << j))
            zero = subset - one
            if one and zero:
                pay.append(
                    amount[j] * charge[t] * sum(mass[m] for m in subset)
                    + solve(t, zero, shown)
                    + solve(t, one, shown)
                )
        return min(pay)

    def committed(when):
        result = Q * sum(charge[t] * amount[j] for j, t in enumerate(when) if t != 3)
        for m in range(8):
            shown = set()
            for t in range(3):
                known = sum((1 << j) for j, d in enumerate(when) if d <= t)
                for other in range(8):
                    if other & known == m & known:
                        shown.update(lists[t][other])
                if len(shown) > caps[t]:
                    return None
                result += due(t, shown, [m])
        return result

    fixed = min(v for sched in product(range(4), repeat=3) if (v := committed(sched)) is not None)
    return solve(0, options, frozenset()), fixed


@pytest.mark.parametrize("seed", range(19))
def test_every_crossing_and_intervals(seed):
    args = fake(seed)
    summary, lines, tape = plan(*args)
    result = audit(*args, summary, lines, tape)
    assert np.all(result[:, :, 1] >= 0)
    assert np.all(result[:, :, 2] == result[:1, :, 2])
    sample = {Fraction(0), Fraction(1), Fraction(8)}
    parts = []
    for _, _, region in cuts(summary):
        v = lines[region]
        parts.append(v)
        knots = [Fraction(0), *steps(v)]
        sample.update(knots)
        sample.update((a + b) / 2 for a, b in zip(knots[:-1], knots[1:], strict=True))
        sample.add(knots[-1] + 1)
    for x in sorted(sample):
        expected = oracle(*(v[0] for v in args), x)
        actual = tuple(
            min(x.denominator * int(a) + x.numerator * int(b) for a, b in f) for f in parts
        )
        assert actual == expected
        assert actual[0] <= actual[1]


def test_common_purchases_and_zero_pricing():
    args = list(fake(224, 5))
    args[0][:] = np.arange(32)
    trace, line, tape = plan(*args)
    assert not tape.any() and not line.any()
    np.testing.assert_array_equal(trace[:, :2], 1)
    table = audit(*args, trace, line, tape)
    assert np.all(table[:, :, :2] == 0)


def test_ties_and_crossings():
    s = np.array([[0, 15], [3, 9], [7, 7], [19, 4]], np.int64)
    assert list(steps(s)) == [Fraction(1, 2), 2, 4]
    for j in GRID:
        expected = min(range(len(s)), key=lambda i: (32 * s[i, 0] + j * s[i, 1], s[i, 1]))
        assert winning(s, j) == expected
    with pytest.raises(ArithmeticError):
        list(steps(s[::-1]))


def test_independent_hidden_reply_and_price_checks():
    args = fake(810)
    t, s, r = plan(*args)
    bad = s.copy()
    bad[0, 0] += 1
    with pytest.raises(ArithmeticError):
        audit(*args, t, bad, r)
    route = np.zeros((1, 8, 3, 3), "u1")
    route[0, 0, 0, 0] = 2
    with pytest.raises(ArithmeticError):
        price(args[0], args[2], args[3], route)
    with pytest.raises(ValueError):
        decode(np.full((1, 8, 3), 255, dtype="u1"))


@pytest.mark.parametrize("example", [np.ones(8) / 8, np.eye(8)[0], np.arange(8) / 28])
def test_positive_integer_prior(example):
    z = integer(example[None, :])
    assert z.min() >= 1 and z.sum() == Q
    assert np.linalg.norm(z / Q - example, ord=1, axis=1)[0] <= 24 / Q


@pytest.mark.parametrize("bad", range(4))
def test_invalid_input(bad):
    inputs = list(fake(13))
    inputs[bad].flat[0] = -1
    with pytest.raises(ValueError):
        plan(*inputs)
