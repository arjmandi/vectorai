from collections import Counter
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from src.reciprocal_data import D, Edition, K, draws, edges, examples, index
from src.story_signals import STOP
from src.subjects import TOKEN


def brute(docs, q, i, j):
    def terms(t):
        return [a for a in TOKEN.findall(t) if len(a.casefold()) > 1 and a.casefold() not in STOP]

    words = [terms(t) for t in docs]
    raw = Counter(v.casefold() for row in words for v in row)
    up = Counter(v.casefold() for row in words for v in row if v[0].isupper())
    cap = {w: up[w] / raw[w] for w in raw}
    freq = [Counter(v.casefold() for v in row) for row in words]
    occurs = {w: {k for k, row in enumerate(freq) if w in row} for w in raw}
    df = {w: len(occurs[w]) for w in raw}
    idf = {w: np.log((len(docs) + 1) / (df[w] + 1)) for w in raw}
    query = {v.casefold() for v in terms(q)}
    common = freq[i] & freq[j]

    def collect(f):
        keys = set(f)
        return [
            len(f),
            sum(idf[w] for w in keys),
            max((idf[w] for w in keys), default=0),
            max((df[w] for w in keys), default=0),
            sum(cap[w] for w in keys),
            max((cap[w] * idf[w] for w in keys), default=0),
            max((cap[w] * df[w] for w in keys), default=0),
            sum(idf[w] * f[w] for w in keys),
            max(f.values(), default=0),
            sum(f.values()),
            sum(cap[w] >= 0.5 for w in keys),
            max((idf[w] * f[w] for w in keys), default=0),
        ]

    x = np.zeros(10)
    x[0] = abs(i - j)
    for a, b in combinations(common, 2):
        u = 1 / len(occurs[a] & occurs[b])
        x[1] += 1
        x[2] = max(x[2], u)
        t = 3 + int(a in query) + int(b in query)
        x[t] = max(x[t], u)
        x[6] = max(x[6], u * max(df[a], df[b]))
        x[7] = max(x[7], u * max(df[a] * cap[a], df[b] * cap[b]))
        x[8] = max(x[8], u * min(df[a], df[b]))
        x[9] = max(x[9], u * df[a] * df[b] / len(docs))
    result = []
    for seen in [False, True]:
        result += collect({w: f for w, f in common.items() if (w in query) == seen})
    node = collect({w: f for w, f in freq[i].items() if w in query})
    node += [len(freq[i]), sum(cap[w] for w in freq[i]), sum(idf[w] for w in freq[i])]
    return np.array(node), np.r_[result, x]


@pytest.mark.parametrize("seed", range(16))
def test_reference(seed):
    rng = np.random.default_rng(seed)
    vocabulary = "the mr song Sean walker Tara day terrace moon aim by green-room".split()
    docs = [
        " ".join(
            w if rng.random() < 0.5 else w.title()
            for w in rng.choice(vocabulary, rng.integers(1, 25))
        )
        for _ in range(25 + 8 * seed)
    ]
    q = "Did Sean meet her on the terrace by moonlight?"
    g = index(docs, [q, "HIDE"])
    h = index(docs, [q, "Sean and the moon."])
    i = np.arange(6, dtype="i")
    j = np.full(6, len(docs) - 1, "i")
    y = [brute(docs, q, t, j[t]) for t in i]
    a, b = [np.stack(items) for items in zip(*y, strict=True)]
    np.testing.assert_allclose(g.nodes(0, i), a, atol=1e-5, rtol=2e-6)
    np.testing.assert_allclose(g.pairs(0, i, j), b, atol=1e-5, rtol=2e-6)
    np.testing.assert_array_equal(g.nodes(0, i), h.nodes(0, i))
    np.testing.assert_allclose(g.pairs(0, i, j), h.pairs(0, j, i), atol=1e-5, rtol=2e-6)
    with pytest.raises(ValueError):
        g.pairs(0, i, i)
    with pytest.raises(ValueError):
        g.nodes(-1, i)


def test_empty():
    idx = index(["the", "he"], ["hello"])
    assert not idx.nodes(0, np.arange(2, dtype="i")).any()


def test_training_only():
    rng = np.random.default_rng(16)
    n = 620
    data = SimpleNamespace(
        docs=["hidden thread " * (1 if k % 9 == 0 else 21) for k in range(n)],
        qs=["Who wrote the letter?"],
        ids=rng.choice(n, size=(1, 512), replace=False),
        scores=-np.sort(rng.normal(size=(1, 512))),
        role=rng.normal(size=(1, 512, 4)),
    )
    b = Edition.load(data)
    q = b.prepare(0)
    assert np.all(q.ids % 9 != 0)
    i, j = edges(len(q.ids))
    a = q.pairs(i, j)
    graph = q.graph()
    np.testing.assert_allclose(graph[: len(i)], a)
    np.testing.assert_allclose(graph[len(i) :], q.pairs(j, i))
    np.testing.assert_array_equal(graph[: len(i), -D:], graph[len(i) :, -D:])
    gold = set(q.ids[[2, 4, 17, -1]])
    nodes, pairs = examples(q, gold, rng)
    assert nodes[2].sum() == pytest.approx(len(q.ids))
    assert nodes[1].sum() == 4
    assert pairs[1].sum() == pytest.approx(10 / 3)
    assert pairs[2].sum() == pytest.approx(2 * (len(q.ids) - 1) + 2 * K)


@pytest.mark.parametrize("seed", range(20))
def test_weights(seed):
    rng = np.random.default_rng(seed)
    hit = rng.random(223) < 0.03
    for i in [*range(9), None]:
        x, w = draws(rng, hit, 24, 32, i)
        allowed = np.ones(223, bool)
        if i is not None:
            allowed[i] = False
            if i >= K:
                allowed[K:] = False
        assert w.sum() == pytest.approx(allowed.sum())
        assert np.all(allowed[x]) and np.all(w[hit[x]] == 1)
        assert np.array_equal(np.sort(x[hit[x]]), np.flatnonzero(hit & allowed))
