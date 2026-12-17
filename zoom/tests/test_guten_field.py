import math

import numpy as np
import pytest

from src.guten import Shelf
from src.guten_terms import Dictionary, solve


def slow(info, stride):
    cuts, p, x, w = info
    words = np.arange(cuts[-1])
    bare = np.zeros(len(words))
    pairs = bare.copy()
    for i, rate in enumerate(w):
        gap = np.abs(x[p[i] : p[i + 1], None] - words).min(0)
        e = rate * (0.35 * (18 / (18 + gap)) ** 2 + 0.65 * (72 / (72 + gap)) ** 2)
        pairs += bare * e
        bare += e
    peaks = []
    where = []
    work = 0
    for a, b in zip(np.r_[0, cuts[:-1]], cuts, strict=True):
        if stride:
            z = np.union1d(np.arange(a, b, stride), b - 1)
        else:
            z = np.union1d([a, b - 1], x[(x >= a) & (x < b)])
        work += len(z)
        v = np.stack([bare + pairs, bare])[:, z]
        peaks.append(v.max(axis=1))
        where.append(z[v.argmax(axis=1)])
    return np.stack(peaks).T, np.stack(where).T, work


@pytest.mark.parametrize("terms", [0, 1, 2, 4, 12, 32])
def test_peak(terms):
    rng = np.random.default_rng(42 + terms)
    for _ in range(25):
        n = int(rng.integers(10, 322))
        right = np.unique(np.r_[rng.integers(1, n, size=rng.integers(15)), n]).astype("i4")
        a = [np.unique(rng.integers(0, n, size=rng.integers(1, 21))) for _ in range(terms)]
        info = (
            right,
            np.cumsum([0, *map(len, a)]).astype("i4"),
            np.asarray(np.concatenate(a) if a else [], "i4"),
            0.1 + rng.random(terms),
        )
        cv = solve(info)
        exact = solve(info, 1)
        np.testing.assert_array_equal(cv[0], exact[0])
        np.testing.assert_array_equal(cv[1], exact[1])
        assert cv[2] <= n == exact[2]
        for step in (0, 1, 4, 96):
            s, loci, c = solve(info, step)
            expected, addr, work = slow(info, step)
            np.testing.assert_allclose(s, expected, rtol=1e-12)
            np.testing.assert_array_equal(loci, addr)
            assert c == work


def test_dict():
    shelf = Shelf.build(["My my; bee bee fly.", "fly; hill", "hill—hill."])
    lex = Dictionary.build(shelf)
    r, p, x, w = lex.inputs("what did BEEs do by the hill?")
    assert x.tolist() == [2, 3, 6, 7] and p.tolist() == [0, 2, 4]
    assert w[0] == math.sqrt(math.log(4 / 1.5))
    assert w[1] == math.sqrt(math.log(4 / 2.5))
    # Repeated occurrences within the same whitespace word count for BM25.
    score, small = lex.lexical("hill Hill", shelf)
    assert score[2] > score[1] > 0 == score[0]
    np.testing.assert_array_equal(score, small)
    assert lex.bytes > 0
    assert lex.inputs("the my of")[1].tolist() == [0]


@pytest.mark.parametrize(
    "entry,change",
    [
        (0, [3, 2]),
        (0, []),
        (1, [1, 2]),
        (1, [0, 3]),
        (2, [1, 1]),
        (2, [2, 6]),
        (2, [2, 0]),
        (3, [0]),
        (3, [np.nan]),
        (3, [2, 1]),
    ],
)
def test_input_checks(entry, change):
    obj = [np.array(x, "i4") for x in ([4], [0, 2], [0, 2])] + [np.array([0.7])]
    obj[entry] = np.array(change, "d" if entry == 3 else "i4")
    with pytest.raises(ValueError):
        solve(obj)
