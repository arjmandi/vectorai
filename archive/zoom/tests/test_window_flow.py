from itertools import product

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.window_flow import Postings, Windows, engine, ids, ordered


def literal(x, y):
    # Independent textbook two-row LCS.
    s = [0] * (len(y) + 1)
    for v in x:
        t = [0]
        for j, w in enumerate(y):
            t.append(max(t[-1], s[j + 1], s[j] + int(v == w)))
        s = t
    return s[-1]


def target(x, y):
    n = len(x)
    scores = [np.array([literal(x[s : s + w], y) for s in range(n - w + 1)]) for w in range(n + 1)]
    best = np.array([max(a) for a in scores])
    regret = best[0] - scores[0]
    for v, t in zip(best[1:], scores[1:], strict=True):
        regret = np.maximum(v - t, np.minimum(regret[:-1], regret[1:]))
    return scores, best, int(regret[0])


def assess(x, y, full=True):
    n = len(x)
    scores, best, regret = target(x, y)
    w = Postings(x).query(y)
    assert w.flow.paths == best[-1]
    assert w.flow.active == sum(v in y for v in x)
    np.testing.assert_array_equal(engine().scan(ids(x), ids(y), False), w.events)
    np.testing.assert_array_equal(engine().scan(ids(x), ids(y), True), w.events)
    for trim in (False, True):
        s = w.progressive(trim)
        v = np.arange(n + 1)
        assert s.regret == regret
        assert np.array_equal(s.best(v), best)
        path = s.spans(v)
        assert np.array_equal(path[:, 1] - path[:, 0], v)
        assert np.all(np.diff(path[:, 0]) <= 0) and np.all(np.diff(path[:, 1]) >= 0)
        got = np.array([w.score(a, b) for a, b in path])
        assert max(best - got) == regret
        for k, r in enumerate(s.optimum):
            hits = np.flatnonzero(scores[r] == k + 1)
            assert len(hits) == s.count[k] and hits[0] == s.starts[k]
    if full:
        for u, items in enumerate(scores):
            for k in range(min(len(y), u) + 2):
                wanted = np.flatnonzero(items >= k)
                for trim in (True, False):
                    starts = w.at(u, k, trim)
                    assert np.all(starts[:-1, 1] + 1 < starts[1:, 0])
                    assert np.array_equal([i for a, b in starts for i in range(a, b + 1)], wanted)
        windows = ids([(i, i + w) for w, row in enumerate(scores) for i in range(len(row))], 2)
        for provider in [
            w.index(1),
            w.index(3),
            w.index(32),
            engine().Wave(w.flow),
            engine().Direct(ids(x), ids(y), False),
            engine().Direct(ids(x), ids(y), True),
        ]:
            assert np.array_equal(provider.lookup(windows), np.concatenate(scores))
    return regret


@pytest.mark.parametrize("n", range(7))
def test_exhaustive(n):
    for x in product(range(2), repeat=n):
        for m in range(5):
            for y in product(range(2), repeat=m):
                assess(x, y, False)


@pytest.mark.parametrize("seed", range(160))
def test_views(seed):
    g = np.random.default_rng(seed)
    n, m = g.integers(1, 16), g.integers(1, 13)
    x = g.integers(-2, 3, n)
    y = g.integers(-2, 5, m)
    assess(x, y)


@pytest.mark.parametrize(
    "m", [0, 1, 2, 63, 64, 65, 66, 120, 127, 128, 129, 191, 192, 193, 255, 256, 257, 511, 512]
)
@pytest.mark.parametrize("alphabet", [1, 2, 11, 1001])
def test_big(m, alphabet):
    g = np.random.default_rng(128 * m + alphabet)
    x = g.integers(0, alphabet, 782, dtype="i")
    y = g.integers(0, alphabet, m, dtype="i")
    w = Postings(x).query(y)
    windows = np.ascontiguousarray(np.sort(g.integers(0, len(x) + 1, (100, 2), dtype="i"), axis=1))
    oracle = np.array([LCSseq.similarity(x[a:b].tolist(), y.tolist()) for a, b in windows])
    for provider in [
        w.index(16),
        w.index(63),
        w.index(95),
        engine().Wave(w.flow),
        engine().Direct(x, y, False),
        engine().Direct(x, y, True),
    ]:
        assert np.array_equal(provider.lookup(windows), oracle)
        assert provider.bytes >= 0
        with pytest.raises(ValueError):
            provider.lookup(ids([[-1, 0]], 2))
    seq = w.progressive()
    s = seq.spans(np.arange(len(x) + 1))
    assert np.max(seq.best(np.arange(len(x) + 1)) - w.index().lookup(s)) == seq.regret
    assert np.all(s[1:, 0] <= s[:-1, 0])
    assert np.all(s[1:, 1] >= s[:-1, 1])


def test_nonconsecutive():
    z = ordered("aba", "ba")
    assert z.events.tolist() == [[1, 0], [2, 1], [3, 0]]
    assert z.score(0, 3) == 2
    assert literal("aa", "ba") == 1


@pytest.mark.parametrize(
    "pair",
    [
        [[1, 1]],
        [[0, 0]],
        [[1, 0], [1, 0]],
        [[1, 0], [2, 1], [3, 1]],
        [[3, 1]],
        [[1, -1]],
        [[5, 0]],
        [[2, 0], [1, 0]],
        [[3, 4]],
        [[1, 2, 3]],
    ],
)
def test_corrupt(pair):
    with pytest.raises(ValueError):
        Windows(4, pair)


@pytest.mark.parametrize("x", [[1.5], [1 << 40], [-(1 << 32)], [[2, 2]], ["3"]])
def test_types(x):
    with pytest.raises(ValueError):
        Postings(x)


def test_invalid():
    z = ordered([], [])
    assert z.progressive().knots.tolist() == [[0, 0]]
    assert z.score(0, 0) == 0
    assert z.index().lookup(np.empty((0, 2), "i")).shape == (0,)
    with pytest.raises(ValueError):
        z.progressive().spans([1])
    with pytest.raises(ValueError):
        z.progressive().best([-1])
    with pytest.raises(ValueError):
        z.at(0, -1)
    with pytest.raises(ValueError):
        z.index(0)
    with pytest.raises(ValueError):
        z.score(1, 0)


def test_earlier_quotation_rules_out_later_winner():
    w = ordered("aaabaab", "aaaab")
    x = w.progressive()
    assert x.regret == 1
    assert x.optimum.tolist() == [1, 2, 3, 4, 6]
    assert w.at(4, 4).tolist() == [[0, 0]]
    assert w.at(6, 5).tolist() == [[1, 1]]
    assert [int(x.best([i])[0]) - w.score(0, i) for i in range(8)] == [0, 0, 0, 0, 0, 0, 1, 0]
