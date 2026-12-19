from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

from src.damage import loss
from src.pause import Visit, simple, terminal, walk


def test_minimum():
    for length in range(1, 60):
        x = "a" * (length // 2) + "b" * (length - length // 2)
        d = Fraction(1, 2 * length + 1)
        assert not terminal(length, d)
        assert terminal(length, d - Fraction(1, 10**6))
        assert not terminal(0, d)
        assert loss(x, x + "c") == d
    with pytest.raises(ValueError):
        terminal(1, -0.01)


def test_online():
    order = (10, 5, 7, 9)
    for seq in product(("", "x", "xy", "yx", "y", "xyz"), repeat=4):
        h = {k: Visit(tuple(x), not x) for k, x in zip(order, seq, strict=True)}
        for tol in (Fraction(), Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(1)):

            def direct(candidates, tol=tol, h=h):
                seen = []
                for k in candidates:
                    if all(loss(h[i].tokens, h[k].tokens) <= tol for i in seen):
                        seen.append(k)
                    else:
                        seen.append(seen[-1])
                return [Counter(h[i].tokens) for i in seen]

            calls = []

            def get(k, calls=calls, h=h):
                calls.append(k)
                return h[k]

            result = walk(order, tol, get)
            assert calls == list(order[: len(calls)])
            assert all(i in calls for i in result)
            assert result == walk(order, tol, h.__getitem__, False)
            assert [Counter(h[i].tokens) for i in result] == direct(order)
            if not tol:
                assert h[result[-1]].tokens == h[simple(order, "until_known", h.__getitem__)].tokens


def test_consume():
    def read(k):
        calls.append(k)
        return Visit(("hello",) if k == 1 else (), k != 1)

    for strategy, expected in [
        ("initial", [0]),
        ("final", [2]),
        ("until_known", [0, 1]),
        ("jump", [0, 2]),
        ("update", [0, 1, 2]),
    ]:
        calls = []
        simple([0, 1, 2], strategy, read)
        assert calls == expected
    with pytest.raises(ValueError):
        walk([0, 0], Fraction(), read)
