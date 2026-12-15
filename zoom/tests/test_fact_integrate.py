from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.fact_codec import encode
from src.fact_integrate import Fixed, Measure, Ranked, bracket, comparison, pair, word


def values(rng, k):
    x = rng.random(k + 1)
    return dict(enumerate((x / x.sum())[:-1]))


def exact(a, b, rule):
    return sum(
        x * y
        for i, x in a.items()
        for j, y in b.items()
        if {"same": i == j, "earlier": i <= j, "later": i >= j}[rule]
    )


@pytest.mark.parametrize("seed", range(240))
def test_best_bound(seed):
    rng = np.random.default_rng(seed)
    a = values(rng, seed % 9)
    b = values(rng, (seed // 2) % 7)
    for rule in ("same", "earlier", "later"):
        assert comparison(a, b, rule) == pytest.approx(exact(a, b, rule), abs=2e-15)
    free, loose = bracket(a, b, "same", False)
    low, high = bracket(a, b, "same")
    assert low == free and high <= loose + 2e-15
    vals = []
    for i, j in product(a.keys() | b.keys() | {-1, -2}, repeat=2):
        x, y = a.copy(), b.copy()
        x[i] = x.get(i, 0) + 1 - sum(a.values())
        y[j] = y.get(j, 0) + 1 - sum(b.values())
        vals.append(sum(z * y.get(k, 0) for k, z in x.items()))
    assert max(vals) == pytest.approx(high, abs=2e-15)
    assert min(vals) == pytest.approx(low, abs=2e-15)


class Letters:
    def encode_batch(self, texts, add_special_tokens):
        return [
            SimpleNamespace(ids=[ord(c) for c in s], offsets=[(i, i + 1) for i in range(len(s))])
            for s in texts
        ]


def item(seed):
    if seed % 13 == 0:
        return Measure(Fixed((0, 0, 2, "10")), int)
    lines = ("152504344003", "30812179474404", "77")
    doc = encode("X", lines, tok=Letters())
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((len(doc.ids), 2)) * (0.2 + seed % 9)
    return Measure(Ranked(doc, lines, x, 1 + seed % 6, 0.5 + seed % 3), lambda w: int(w) % 22)


@pytest.mark.parametrize("seed", range(315))
def test_same_decision(seed):
    s = item(seed)
    y = word(s)
    full = word(item(seed), True)
    assert y.answer == full.answer and y.visited <= full.total == full.visited
    assert y.lo <= full.lo + 1e-14 and full.hi <= y.hi + 1e-14
    rule = ("same", "earlier", "later")[seed % 3]
    for tight in [True, False]:
        a, b = item(seed), item(seed + 1)
        result = pair(a, b, rule, tight=tight, parallel=bool(seed % 2))
        left, right = item(seed), item(seed + 1)
        all_ = pair(left, right, rule, True)
        expected = exact(left.weights, right.weights, rule)
        assert result.answer == all_.answer
        assert result.lo <= expected + 1e-14 and expected <= result.hi + 1e-14
        assert result.visited <= all_.visited == all_.total
        assert all_.lo == pytest.approx(expected, abs=2e-14)
        assert result.exposed <= all_.exposed + 1e-14
