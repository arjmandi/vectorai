from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.damage import compute, f1, interval, loss, safe, table


def bag(v):
    return [k for k, n in enumerate(v) for _ in range(n)]


def score(a, r):
    n = sum(a) + sum(r)
    return Fraction(2 * sum(map(min, a, r)), n) if n else Fraction()


def test_exhaustive():
    # Up to six words, plus references with fillers and larger multiplicities.
    cases = [x + (0,) for x in product(range(3), repeat=3)]
    refs = list(product(range(4), range(4), range(4), range(3)))
    scores = {a: [score(a, r) for r in refs] for a in cases}
    for a, b in product(cases, repeat=2):
        peak = max(s - t for s, t in zip(scores[a], scores[b], strict=True))
        x, y = bag(a), bag(b)
        sharp, relaxed, lower, upper, ref = compute(x, y, True)
        assert lower <= peak == sharp.value == loss(x, y) <= relaxed.value <= upper <= 1
        assert ref <= Counter(x)
        assert sharp.length == ref.total()
        assert sharp.overlap == (ref & Counter(y)).total()
        assert f1(x, ref) - f1(y, ref) == peak


def test_interval():
    for a in range(24):
        for b in range(24):
            for common in range(1 + min(a, b)):
                s = a - common
                z = interval(a, b, s)
                v = [Fraction(0)] + [
                    Fraction(2 * u, a + u) - Fraction(2 * max(0, u - s), b + u)
                    for u in range(1, a + 1)
                ]
                assert z.value == max(v)
                assert z.length == v.index(max(v))
                x = range(a)
                y = range(s, s + b)
                assert loss(x, y) == z.value
    assert interval(10**12, 10**18, 10**9).length > 0
    with pytest.raises(ValueError):
        interval(5, 2, 1)


def test_dp():
    rng = np.random.default_rng(90041)
    for k in range(1, 8):
        for _ in range(15):
            groups = [(i, x := int(rng.integers(2, 20)), int(rng.integers(1, x))) for i in range(k)]
            res, _ = table(groups)
            ref = [0]
            for _, x, y in groups:
                n = len(ref) - 1
                ref = [
                    min(ref[u - j] + min(j, y) for j in range(max(0, u - n), min(x, u) + 1))
                    for u in range(n + x + 1)
                ]
            assert res == ref
            x = Counter({t: n for t, n, _ in groups})
            y = Counter({t: n for t, _, n in groups})
            sharp, relaxed, *_ = compute(x, y, True)
            assert sharp.value <= relaxed.value
    with pytest.raises(ValueError):
        table([("x", 2, 3)])
    with pytest.raises(ValueError):
        compute(Counter({"x": -1}), "a")


def test_triangle():
    data = list(map(bag, product(range(3), repeat=3)))
    bounds = {(i, j): loss(x, y) for i, x in enumerate(data) for j, y in enumerate(data)}
    for i, j, k in product(range(len(data)), repeat=3):
        assert bounds[i, k] <= bounds[i, j] + bounds[j, k]
    x = ["abcd", "abce", "abfe"]
    d = {(i, j): loss(a, b) for i, a in enumerate(x) for j, b in enumerate(x)}
    assert d[0, 2] == Fraction(2, 3) and d[0, 1] == d[1, 2] == Fraction(2, 5)
    assert safe([0, 1], 2, d, Fraction(2, 5), adjacent=True)
    assert not safe([0, 1], 2, d, Fraction(2, 5))


def test_counterexamples():
    assert loss([], ["one"]) == 0
    assert loss(["one"], []) == 1
    assert loss("one", "oen") == 0
    assert loss("ab", "ac") == Fraction(2, 3) > 1 - f1("ab", "ac")
    assert compute("aa", "a")[1].value == Fraction(2, 3)
    assert loss("aa", "a") == Fraction(1, 3)
    assert loss("a", "aa") != loss("a", "aaaa")
    assert loss("ab", "abcdef") != loss("abcdef", "ab")
