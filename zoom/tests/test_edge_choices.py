from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from src.edge_data import Article, Mention, pairs
from src.edge_decide import Cut, alternatives, choose, matches, winner
from src.edge_features import FAMILIES, make, next_best, partition
from src.edge_law import SCALE, Law


@pytest.mark.parametrize("seed", range(50))
def test_best(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 200)
    prob = rng.integers(0, 40, n)
    good = rng.random(n) < prob / 40
    total = int(good.sum() + 2)
    for x, floor, high in ((prob, 0, SCALE), (prob.astype("f") - 15.0, -7, 100)):
        best, small = choose(x, good, total, floor, high)
        options = [x > p for p in (floor, high, *np.unique(x)) if p >= floor]
        expected = max(
            options,
            key=lambda m: (Fraction(2 * int(good[m].sum()), int(m.sum() + total)), -m.sum()),
        )
        np.testing.assert_array_equal(x > best.price, expected)
        assert best.ok == int(good[expected].sum())
        assert small.n <= best.n and 20 * small.ok >= 19 * small.n
        assert small.ok == max(
            int(good[m].sum())
            for m in options
            if m.sum() <= best.n and good[m].sum() * 20 >= 19 * m.sum()
        )


def test_whole_ties():
    x = np.array([0, 1, 1, 2, 3])
    good = np.array([1, 0, 0, 1, 0], bool)
    best, small = choose(x, good, 2)
    assert best.n == 2 and small.n == 0
    assert choose(x, good, 2, floor=8)[0].n == 0
    assert choose(np.array([2, 1, 1, 1]), np.array([1, 1, 0, 0], bool), 2)[0].n == 1
    assert choose(np.array([], int), np.array([], bool), 1)[0].n == 0
    with pytest.raises(ValueError):
        choose(x, good, 1)


def test_matching():
    ids = np.array([0, 3, 10, 11, 12, 20, 900])
    t = np.array([0, 3, 7, 8, 9, 10, 19, 20, 99, 1000])
    np.testing.assert_array_equal(matches(ids, t), np.isin(ids, t))
    assert not matches(ids, np.array([], int)).any()
    assert not matches(np.array([], int), ids).any()
    with pytest.raises(ValueError):
        matches(ids[::-1], t)


def test_choices():
    a, b = Cut(5, 6, 4, 10), Cut(3, 10, 5, 10)
    assert winner(dict(x=a, y=b)) == "x"
    saved = {
        "context.direct": a,
        "context.upper": b,
        "context.lower": a,
        "typed.direct": Cut(1, 10, 6, 10),
        "other.field": Cut(2, 10, 10, 10),
    }
    assert alternatives(saved)["strongest"] == "typed.direct"
    assert alternatives(saved)["closure"] == "context.lower"


@pytest.mark.parametrize("n", (2, 3, 5, 12))
def test_neighbors(n):
    rng = np.random.default_rng(41367 + n)
    h, t = pairs(n)
    raw = rng.integers(-2, 3, (len(h), 96)).astype("f")
    row, k = np.nonzero(raw > 0)
    alt, rev = next_best(raw, h, t, h[row], t[row], row, k)
    for i, j, a, b in zip(row, k, alt, rev, strict=True):
        assert a == raw[(h == h[i]) & (t != t[i]), j].max(initial=-1000)
        assert b == raw[(t == t[i]) & (h != h[i]), j].max(initial=-1000)


def test_isolation():
    a = Mention(0, 0, 1, "PER", "Alice")
    b = Mention(0, 2, 3, "LOC", "Oz")
    doc = Article("Oz", (("Alice", "entered", "Oz"),), ((a,), (b,)))
    doc2 = replace(doc, entities=((replace(a, kind="LOC"),), (b,)))
    raw = np.full((2, 96), -8, "f")
    raw[0, 1] = 4
    raw[1, 3] = 0
    counts = np.zeros((96, 192), int)
    counts[1, 98] = 40
    law = Law(np.full(96, 40, int), counts)
    p = make([doc], [0, 2], raw, law)
    q = make([doc2], [0, 2], raw, law)
    assert p.index.tolist() == [1, 98, 99]
    assert p.folds.tolist() == [partition("Oz")] * 3
    for family in FAMILIES:
        names, x = p.select(family)
        assert tuple(p.names[: len(names)]) == names
        other = q.select(family)[1]
        assert np.array_equal(x, other) == (family != "typed")
    assert p.design[1, p.names.index("context.impl_in")] == 4
    assert p.design[1, p.names.index("local.token_first_gap")] == -2
    raw2 = raw.copy()
    raw2[1] += 1
    more = make([doc], [0, 2], raw2, law)
    np.testing.assert_array_equal(more.select("local")[1][0], p.select("local")[1][0])
    with pytest.raises(ValueError):
        make([doc], [0, 8], raw, law)
    with pytest.raises(ValueError):
        make([doc], [0, 2], np.zeros((2, 95)), law)
