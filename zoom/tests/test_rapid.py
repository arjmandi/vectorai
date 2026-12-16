from itertools import groupby

import numpy as np
import pytest

from src.native import extension
from src.rapid import (
    ENCODERS,
    LEX,
    Book,
    Plan,
    Prepared,
    by_positions,
    mass_limit,
    price,
    purchase,
    ranking,
)


def sequence(rng, n):
    return list(map(int, rng.integers(10, 18, n)))


def setup(seed):
    rng = np.random.default_rng(seed)
    q = sequence(rng, 1 + seed % 29)
    docs = [sequence(rng, j) for j in range(24)]
    words = [[101, 2, *x, 102] for x in docs]
    x = np.concatenate(words).astype("<u2")
    ptr = np.r_[0, np.cumsum(list(map(len, words)))].astype("i")
    ask = np.array([101, 1, *q, 102, *([103] * (29 - len(q)))], "<u2")
    lex = extension("rapid").Lex(x, ptr, np.array([10], "<u2"))
    k = rng.permutation(len(docs)).astype("i")
    return q, docs, ptr, x, ask, lex, k


def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = dp
        dp = [0]
        for j, y in enumerate(b):
            dp.append(max(dp[-1], prev[j + 1], prev[j] + (x == y)))
    return dp[-1]


def longest(q, p):
    def groups(offset):
        for same, g in groupby(
            i < len(q) and 0 <= i + offset < len(p) and q[i] == p[i + offset] for i in range(len(q))
        ):
            if same:
                yield len(list(g))

    return max([0] + [n for s in range(-len(q), len(p)) for n in groups(s)])


@pytest.mark.parametrize("seed", range(40))
def test_alignment(seed):
    raw, docs, _, _, ask, lex, ids = setup(seed)
    q = [w for w in raw if w != 10]
    y = lex.read(ask, ids)
    assert np.isfinite(y).all()
    for j, row in zip(ids, y, strict=True):
        p = docs[j]
        assert row[0] == len(q)
        assert row[2] == len(p)
        assert row[5] == sum(w in p for w in q)
        assert row[17] == sum(x in q for x in p)
        assert row[21] == longest(q, p)
        assert row[22] == lcs(q, p)
        assert row[25] == sum(
            q[i : i + 2] == p[h : h + 2] for i in range(len(q) - 1) for h in range(len(p) - 1)
        )
    with pytest.raises(ValueError):
        lex.read(ask, np.array([len(docs)], "i"))


def test_feature_values():
    rng = np.random.default_rng(38)
    _, _, ptr, words, ask, _, ids = setup(15)
    doc = rng.normal(size=(len(words), 96)).astype("f")
    q = rng.normal(size=(32, 96)).astype("f")
    doc /= np.linalg.norm(doc, axis=1, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    op = Prepared(doc, ptr)
    scalar = op.scores(q, ids)
    x = op.field(q, ids, ask)
    assert x.shape == (len(ids), 70)
    np.testing.assert_allclose(scalar, x[:, 0], atol=1e-7)
    assert set(ranking(ids, scalar)) <= set(ids)
    assert price(np.ones((len(ids), LEX)), "relative", x).shape == (len(ids), LEX + 70)
    with pytest.raises(ValueError):
        Book(["one"] * len(ids), words, ptr, (1,))


@pytest.mark.parametrize("mode", ENCODERS)
def test_decisions(mode):
    p = Plan("fixed", 32, mode, "plain")
    size = np.full(32, 15)
    assert purchase(p, size, None, None) == slice(None)
    assert by_positions(size, 119) == 8
    assert by_positions(size, 15 * 15) == 15
    assert by_positions(size, 15 * 33) == 32
    assert mass_limit(np.zeros(32), 0.4) == 13
    assert mass_limit(np.full(32, -40.0), 1.0) == 32
    assert mass_limit(np.zeros(32), 0.05) == 8
    with pytest.raises(ValueError):
        Plan("unknown", 32, mode, "plain")
    with pytest.raises(ValueError):
        Plan("mass", 64, mode, "plain", 1.01)
