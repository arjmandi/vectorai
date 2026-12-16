from collections import defaultdict
from functools import cache

import numpy as np
import pytest

from src.census import solve
from src.enumeration import normalize
from src.membership import solve as old
from src.membership import vocabulary


@cache
def sets(i, n):
    if i >= n:
        return ((),)
    return sets(i + 1, n) + tuple(((i, j), *z) for j in range(i + 1, n + 1) for z in sets(j, n))


def brute(words, s):
    logs = np.full(4, -np.inf)
    mass = defaultdict(lambda: np.full(4, -np.inf))
    spans = {
        (i, j): normalize(" ".join(words[i:j]))
        for i in range(len(s))
        for j in range(i + 1, len(s) + 1)
    }
    for seq in sets(0, len(s)):
        c = min(3, len(seq))
        score = sum(s[i, 0] + s[j - 1, 1] for i, j in seq)
        logs[c] = np.logaddexp(logs[c], score)
        for k in {spans[t] for t in seq}:
            mass[k][c] = np.logaddexp(mass[k][c], score)
    norm = np.where(np.isfinite(logs), logs, 0)
    return logs, {k: np.exp(v - norm) for k, v in mass.items()}


def labels(words, spans):
    return [normalize(" ".join(words[a:b])) for a, b in spans]


def strings(words, table, w, price):
    return set(labels(words, table.select(w, price)))


@pytest.mark.parametrize("seed", range(140))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 7
    words = tuple(
        rng.choice(["Hi", "the", "hi", "A", "in", "an", "?", "in", "Hi there", "there"], n)
    )
    s = rng.normal(size=(n, 2)) * [0.0, 0.01, 1.0, 19.0, 113.0][seed % 5]
    vocab = vocabulary(words)
    z, ref = brute(words, s)
    dense = solve(s, vocab, 0, dense=True)
    fast = solve(s, vocab, 0)
    assert np.allclose(z, fast.logz, rtol=0, atol=1e-10)
    keys = labels(words, fast.spans)
    assert len(keys) == len(ref) and set(keys) == set(ref)
    assert np.array_equal(dense.conditional, fast.conditional)
    assert np.array_equal(dense.spans, fast.spans)
    assert np.allclose(np.array([ref[k] for k in keys]), fast.conditional, rtol=0, atol=1e-10)
    other = old(s, vocab, 0, 0.25, dense=True)
    p, e = fast.probabilities(fast.mixture())
    q, u = other.probabilities()
    assert np.array_equal(other.spans, fast.spans)
    assert np.allclose(p, q, rtol=0, atol=1e-10)
    assert np.isclose(e, u, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", range(60))
def test_all_mixtures(seed):
    rng = np.random.default_rng(seed + 220)
    n = 7 + seed % 27
    words = tuple(
        rng.choice(
            ["a", "an", "there", "there the", "1", "1!", "4", "5", "a.k.a.", "A", "!", "did", "no"],
            n,
        )
    )
    s = rng.normal(size=(n, 2)) * [0.03, 1.0, 4.0, 11.0][seed % 4]
    vocab = vocabulary(words)
    full = solve(s, vocab, 0, dense=True)
    fast = solve(s, vocab, 0.18)
    dense = solve(s, vocab, 0.18, dense=True)
    assert np.array_equal(fast.spans, dense.spans)
    assert np.array_equal(fast.conditional, dense.conditional)
    assert fast.cutoff <= 0.18 and fast.bound >= fast.cutoff
    labels_fast = set(labels(words, fast.spans))
    for k, row in zip(labels(words, full.spans), full.conditional, strict=True):
        if k not in labels_fast:
            assert row.max() < fast.cutoff
    for w in [*np.eye(4), *rng.dirichlet(np.ones(4), size=10)]:
        prob, e = full.probabilities(w)
        assert max(prob.max(), e) >= fast.bound - 1e-12
        for price in (0.18, 0.44, 1.0):
            assert strings(words, full, w, price) == strings(words, fast, w, price)


def test_all_blank():
    words = ("a", "the", "??", "an", "!")
    q = solve(np.zeros((5, 2)), vocabulary(words), 0.9)
    assert len(q.spans) == 1
    assert np.allclose(q.conditional, [[0, 1, 1, 1]])
    assert len(q.select([0.0, 0.0, 0.0, 1.0], 1.0)) == 1
    assert len(q.select([0.6, 0.4, 0.0, 0.0], 1.0)) == 0


def test_tiny_count():
    words = ("Joe", "and", "Jo", "a", "Joe", "and", "Jo")
    s = np.full((7, 2), -100.0, float)
    s[0] = [120.0, 150.0]
    q = solve(s, vocabulary(words), 0.0)
    assert q.mixture()[1] == 1.0
    z, m = brute(words, s)
    assert np.allclose(z, q.logz)
    assert np.allclose([m[k] for k in labels(words, q.spans)], q.conditional, rtol=0, atol=1e-11)
    assert q.conditional[:, 3].sum() > 1.0


def test_singleton_exception():
    words = tuple("ABCDEFGHIJKLMNO")
    q = solve(np.zeros((15, 2)), vocabulary(words), 0.9)
    p, e = q.probabilities([0, 1, 0, 0])
    assert e == 0 and 0 < p.max() < 0.9
    assert len(q.select([0, 1, 0, 0], 0.9)) == 1


def test_errors():
    q = solve(np.zeros((1, 2)), vocabulary(("Hi",)))
    assert np.allclose(q.mixture(np.zeros(4), 1), [0.5, 0.5, 0, 0])
    with pytest.raises(ValueError):
        q.probabilities([0, 0, 0, 1])
    with pytest.raises(ValueError):
        q.select([1, 0, 0, 0], 0.01)
    with pytest.raises(ValueError):
        q.mixture([0, 0, 0, 0], 1.1)
    with pytest.raises(ValueError):
        q.mixture(None, 0.5)
    with pytest.raises(ValueError):
        solve(np.zeros((4, 2)), vocabulary(("Hi",)))
    with pytest.raises(ValueError):
        solve(np.zeros((1, 2)), vocabulary(("Hi",)), -0.5)
