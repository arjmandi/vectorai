from itertools import product

import numpy as np
import pytest

from src.two_alignments import balanced, overlap, subsequence


def example(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 6
    alphabet = 2 + seed % 3
    return tuple(
        tuple(rng.integers(alphabet, size=p).tolist()) for p in (n, 1 + seed % 4, 2 + seed % 5)
    )


def enumerate_pairs(s, t, r):
    ids = [tuple(j for j in range(len(s)) if i & (1 << j)) for i in range(1 << len(s))]
    x = [set(a) for a in ids if subsequence(tuple(s[j] for j in a), t)]
    y = [set(a) for a in ids if subsequence(tuple(s[j] for j in a), r)]
    bits = {(len(a), len(b), len(a & b)) for a in x for b in y}
    return {
        p
        for p in bits
        if not any(all(i <= j for i, j in zip(p, q, strict=True)) for q in bits if q != p)
    }


@pytest.mark.parametrize("seed", range(105))
def test_exact_frontier(seed):
    s, t, r = example(seed)
    p = balanced(s, (t, r))
    expected = enumerate_pairs(s, t, r)
    assert {q.point() for q in p.pairs} == expected
    assert len(p.pairs) == len(expected)


@pytest.mark.parametrize("seed", range(96))
def test_direct_all_outputs(seed):
    s, t, r = example(seed)
    p = balanced(s, (t, r))
    candidates = []
    for choice in product([0, 1, 2], repeat=len(s)):
        a = tuple(j for j, v in enumerate(choice) if v == 2)
        b = tuple(j for j, v in enumerate(choice) if v)
        candidates.append([len(a), len(b), overlap(s, t, a), overlap(s, r, b)])
    x, y, a, b = np.asarray(candidates).T
    for c, d in ((1, 1), (3, 4), (1, 5), (2, 3), (len(s), len(s)), (3, 2), (0, 0)):
        for w in (0.1, 0.5, 0.75):
            want = ((a * w + b * (1 - w))[(x <= c) & (y <= d)]).max()
            got = p.ceiling(c, d, w)
            assert got.nested and len(got.first) <= c and len(got.second) <= d
            assert np.isclose(got.score1 * w + got.score2 * (1 - w), want)
            assert np.isclose(got.score1, overlap(s, t, got.first))
            assert np.isclose(got.score2, overlap(s, r, got.second))
            independent = p.separate(c, d)
            assert np.isclose(independent.score1, a[x <= c].max())
            assert np.isclose(independent.score2, b[y <= d].max())
            assert independent.score1 * w + independent.score2 * (1 - w) >= want - 1e-12
        if c <= d:
            q = p.append(s, (t, r), c, d)
            assert q.nested and q.score <= p.ceiling(c, d).score + 1e-12


@pytest.mark.parametrize(
    "s,t,r",
    [
        ((), (), ()),
        ((1, 2), (), (1, 2)),
        ((1,), (), ()),
        ((), (1, 2), (1, 2)),
        (tuple("cab"), tuple("a"), tuple("cb")),
        (("ab", "b", "a"), ("ab",), ("b", "a")),
    ],
)
def test_degenerate(s, t, r):
    p = balanced(s, (t, r))
    assert {q.point() for q in p.pairs} == enumerate_pairs(s, t, r)
    got = p.ceiling(4, 8)
    assert got.nested and got.score <= p.separate(4, 8).score + 1e-12


def test_cannot_recover_different_physical_occurrences():
    s = tuple("abca")
    p = balanced(s, (tuple("ab"), tuple("ca")))
    assert {(2, 2, 0), (2, 1, 1), (1, 2, 1)} == {q.point() for q in p.pairs}
    assert p.separate(2, 2).score == 1.0 and p.ceiling(2, 2).score < 1.0


def test_reject():
    p = balanced((1,), ((1,), (1,)))
    with pytest.raises(ValueError):
        p.ceiling(-1, 4)
    with pytest.raises(ValueError):
        p.ceiling(3, 5, 1.1)
    with pytest.raises(ValueError):
        p.separate(3, -1)
    with pytest.raises(ValueError):
        p.append((1,), ((1,), (1,)), 5, 2)
