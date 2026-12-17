from collections import Counter
from fractions import Fraction as Q
from math import lcm

import numpy as np
import pytest

from experiments.common import tokens
from src.native import extension
from src.olive import decisions
from src.plum import Source, menu, probabilities, rows, tickets


def direct(words, x, w):
    bags = [Counter(t) for t in words]

    def agreement(i, j):
        k = len(words[i]) + len(words[j])
        return Q(2 * sum((bags[i] & bags[j]).values()), k) if k else Q(0)

    live = [i for i in range(len(x)) if np.isfinite(x[i])]

    def key(i):
        return (x[i], -i)

    start = max(live, key=key)
    mass = [sum(int(w[j]) for j in live if bags[i] == bags[j]) if words[i] else 0 for i in live]
    value = [sum(agreement(i, j) * int(w[j]) for j in live) for i in live]
    peak = max(range(len(live)), key=lambda i: (mass[i], *key(live[i])))
    pick = max(range(len(live)), key=lambda i: (value[i], *key(live[i])))
    amount = mass[peak]
    k = max(1, max(map(len, words)))
    decision = (False,) * 4
    if amount > 0:
        rest = [
            sum(int(w[j]) for j in live if bags[live[peak]] != bags[j] and len(words[j]) == r)
            for r in range(1, k + 1)
        ]
        out, _ = decisions(len(words[live[peak]]), amount, rest)
        decision = tuple(int(a == 1) for a in out)
    tied = (
        len(
            {
                tuple(sorted(words[live[i]]))
                for i in range(len(value))
                if value[i] == value[pick] and words[live[i]]
            }
        )
        if value[pick] > 0
        else 0
    )
    return (
        (
            start,
            live[peak],
            live[pick],
            amount,
            sum(int(z) for z, v in zip(w, words, strict=True) if not v),
            len(words[live[peak]]) if amount else 0,
            *decision,
        ),
        value[pick],
        tied,
    )


@pytest.mark.parametrize("seed", range(96))
def test_exact_distribution(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 16)
    length = [0, 1, 3, 7, 30][seed % 5]
    words = [list(map(int, rng.integers(0, 4, rng.integers(length + 1)))) for _ in range(n)]
    if seed % 2 and n > 2:
        words[-1] = list(reversed(words[0]))

    def occurrences(row):
        return [v * 31 + row[:i].count(v) for i, v in enumerate(row)]

    table = rows(occurrences(v) for v in words)
    x = rng.integers(-2, 3, (5, n)).astype("f")
    absent = rng.random(x.shape) < 0.2
    absent[:, 0] = False
    x[absent] = -np.inf
    w = rng.integers(0, 17, x.shape, dtype=np.int64)
    w[absent] = 0
    w[:, 0] += 1
    w[0, 0] = (1 << 25) - w[0, 1:].sum()
    u = table.read(x, w, 5)
    assert table.groups == len({tuple(sorted(v)) for v in words})
    for i, r in enumerate(u):
        expected, value, tied = direct(words, x[i], w[i])
        assert tuple(r[:10]) == expected
        assert Q((int(r[10]) << 64) + int(r[11]), lcm(*range(1, 2 * table.limit + 1))) == value
        assert r[12] == tied
    for m in range(5):
        mod = table.read(x, w, m)
        np.testing.assert_array_equal(mod[:, :3], u[:, :3])
        if m:
            np.testing.assert_array_equal(mod[:, 5 + m], u[:, 5 + m])
    np.testing.assert_array_equal(u[:, :2], table.read(x, w, 6)[:, :2])


def test_capacity():
    k = 30
    g = rows([range(k), range(k - 1), [k - 1]])
    x = np.array([[0, 1, 2], [4, 2, 1]], "f")
    w = np.array([[0, 11800, 3100], [1 << 25, 0, 0]], np.int64)
    u = g.read(x, w, 5)
    assert not u[0, 9] and u[0, 12] == 2
    assert u[0, 2] == 1
    assert u[1, 2] == 0 and u[1, 10] > 0
    d = lcm(*range(1, 61))
    assert d * (1 << 25) * 3600 < (1 << 128)


@pytest.mark.parametrize("n", (1, 2, 30, 31, 100, 384))
def test_shape(n):
    a, b = menu(n)
    assert list(zip(a, b, strict=True)) == [
        (i, j) for i in range(n) for j in range(i, min(i + 30, n))
    ]
    assert a.size <= 12288


@pytest.mark.parametrize("seed", range(28))
def test_real_character_cuts(seed):
    rng = np.random.default_rng(seed)
    text = "A RED-apple, a red apple. The red apple"
    a = np.array(
        [
            [0, 1],
            [2, 5],
            [5, 6],
            [6, 9],
            [9, 11],
            [11, 12],
            [13, 14],
            [15, 18],
            [19, 24],
            [24, 25],
            [26, 29],
            [30, 33],
            [34, 39],
        ]
    )
    cap = 1 + seed % 5
    book = Source.make(text, a, tokens, cap)
    x = rng.integers(-3, 4, (2, len(a), 2)).astype("f")
    x[:, (rng.random(len(a)) < 0.2) & (np.arange(len(a)) > 1)] = -np.inf
    v = book.combine(x)
    choice, meta = book.sweep(x, (0.5, 2.0), (25, 6))
    assert np.isfinite(meta).all()
    words = [tokens(text[a[i, 0] : a[j, 1]]) for i, j in zip(book.first, book.last, strict=True)]
    positions = [list(range(i, j + 1)) for i, j in zip(book.first, book.last, strict=True)]
    for t, beta in enumerate((0.5, 2.0)):
        p, c = probabilities(v, np.full(2, beta))
        np.testing.assert_allclose(p.sum(1), [1.0, 1.0], rtol=1e-14)
        for d, depth in enumerate((25, 6)):
            w = tickets(c, depth)
            for i in range(2):
                out, value, _ = direct(words, v[i], w[i])
                pos = direct(positions, v[i], w[i])[0][2]
                z = book.intervals(np.array([out[0], out[1], pos, out[2]]))
                np.testing.assert_array_equal(choice[i, t, d], z)
                assert abs(meta[i, t, d, -3] - float(value / (1 << depth))) < 1e-14


@pytest.mark.parametrize(
    "bad",
    [
        ((), ()),
        ((1, 1), ()),
        ((0, 2), (1, 1)),
        ((0, 1), (-1,)),
        ((0, 2), (1,)),
        ((0, 31), range(31)),
        ((0, 1), (65536,)),
    ],
)
def test_bad_structure(bad):
    with pytest.raises(ValueError):
        extension("plum").Table(*[np.array(t, "i") for t in bad])


@pytest.mark.parametrize(
    "x,w,m",
    [
        ([1, 1], [0, 0], 5),
        ([0, 2], [1, -1], 1),
        ([0, 1], [1 << 25, 1], 2),
        ([2, 0], [1, 1], 7),
        ([1, 0], [1, 1], -1),
        ([1, 2], [1], 5),
        ([np.inf, 0], [0, 1], 3),
        ([np.nan, 1], [0, 1], 5),
        ([-np.inf, 2], [1, 0], 5),
    ],
)
def test_bad_distribution(x, w, m):
    tab = rows([[0], [1]])
    with pytest.raises(ValueError):
        tab.read(np.array([x], "f"), np.array([w], "i8"), m)
