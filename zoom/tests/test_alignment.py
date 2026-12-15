import itertools

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.alignment import check, coarse, conservative, integrate, one_step, ragged, scores, truth


def strings(n):
    return ["".join(w) for k in range(n + 1) for w in itertools.product("ab", repeat=k)]


def slow(a, b):
    v = [0] * (len(b) + 1)
    for x in a:
        nxt = [0]
        for j, y in enumerate(b):
            nxt.append(max(v[j + 1], nxt[-1], v[j] + (x == y)))
        v = nxt
    return v[-1]


@pytest.mark.parametrize("target", strings(5))
def test_exhaustive(target):
    x = strings(4)
    h = truth(x, target, 8)
    u = integrate(h)
    assert h.min() >= 0 and np.array_equal(u[:, 0, -1], h[:, 0, :].sum(1))
    for j, w in enumerate(x):
        for a, b in itertools.combinations_with_replacement(range(9), 2):
            assert u[j, a, b] == slow(w, target[a * len(target) // 8 : b * len(target) // 8])
    for g in (1, 2, 4, 8):
        low = coarse(h, g)
        assert np.array_equal(low, truth(x, target, g))
        assert np.array_equal(integrate(low), u[:, :: 8 // g, :: 8 // g])
    pack = ragged(list(itertools.product(range(len(x)), repeat=2)))
    exact = scores(u, *pack)
    assert exact.tolist() == [
        LCSseq.similarity(a + b, target) for a, b in itertools.product(x, repeat=2)
    ]
    for cut in (1, 2, 4):
        assert np.all(scores(u, *pack, cut) <= exact)
        assert np.all(scores(u, *pack, cut, True) >= exact)


@pytest.mark.parametrize("seed", range(106))
def test_multiple_words(seed):
    r = np.random.default_rng(seed)
    x = [
        r.integers(0, 8, size=k).tolist()
        for k in (0, 1, 7, 63, 64, 65, 66, 100, 128, 129, 322, 414)
    ]
    target = r.integers(0, 9, size=r.integers(1, 418)).tolist()
    h = truth(x, target, 32)
    assert (h[:, 0].sum(1) <= np.array(list(map(len, x)))).all()
    u = integrate(h)
    for i, seq in enumerate(x):
        lo, hi = np.sort(r.integers(0, 33, size=(46, 2)), axis=1).T
        for a, b in zip(lo, hi, strict=True):
            assert u[i, a, b] == LCSseq.similarity(
                seq, target[a * len(target) // 32 : b * len(target) // 32]
            )
    paths = [r.choice(len(x), size=r.integers(0, 9)).tolist() for _ in range(48)]
    case = ragged(paths)
    expected = np.array([LCSseq.similarity([w for i in p for w in x[i]], target) for p in paths])
    lower = 0
    upper = np.inf
    for g in (1, 2, 4, 8, 16, 32):
        lo = scores(u, *case, g)
        hi = scores(u, *case, g, True)
        assert (lo >= lower).all() and (hi <= upper).all()
        assert (lo <= expected).all()
        # A coarser certified upper covers the exact GRID endpoint. At the
        # finest grid it equals that endpoint, not necessarily every split.
        if g < 32:
            assert np.all(hi >= expected)
        assert (
            expected - lo
            <= np.maximum(0, np.array(list(map(len, paths))) - 1)
            * max(0, (len(target) + g - 1) // g - 1)
        ).all()
        assert np.array_equal(lo, scores(integrate(coarse(h, g)), *case))
        lower, upper = lo, hi
    assert (lower == upper).all()


@pytest.mark.parametrize("seed", range(96))
def test_learned(seed):
    r = np.random.default_rng(seed)
    z = r.random((8, 16))
    t = np.triu(r.random((8, 16, 16)), 1)
    t = t / (t.sum(2, keepdims=True) + r.random((8, 16, 1)))
    h = conservative(z, t)
    v = integrate(h)
    assert np.allclose(v[:, 0, -1], z.sum(1))
    assert np.all(np.diff(v, axis=1) <= 1e-10)
    assert np.all(np.diff(v, axis=2) >= -1e-10)
    words = [[], [1, 2, 3], [7, 6, 0, 1], [0, 1], [3, 4, 5, 0, 1]]
    args = ragged(words)
    expected = []
    for p in words:
        top = np.zeros(17)
        for i in p:
            top = one_step(top, v[i])
        expected.append(top[-1])
    for k in (1, 2, 4, 8, 16):
        lo = scores(v, *args, k)
        hi = scores(v, *args, k, True)
        assert np.all(lo <= np.array(expected) + 1.0e-11)
        assert np.all(hi >= np.array(expected) - 1.0e-11)
        assert np.allclose(integrate(coarse(h, k)), v[:, :: 16 // k, :: 16 // k])
    assert np.allclose(expected, scores(v, *args))


def test_information_limit():
    # The diagonals of unobserved secret sequences can point opposite ways.
    # "ab" matches either "aa" or "bb" in one position. A predictor that sees
    # their mean has no preferred position. A reference-aware split does better
    # for the two possible one-token references.
    z = [truth(["a", "b"], target, 2) for target in ["a", "b"]]
    packed = ragged([[0, 1]])
    assert all(scores(integrate(v), *packed) == 1 for v in z)
    assert scores(integrate(np.mean(z, axis=0)), *packed) == 0.5
    with pytest.raises(ValueError):
        check(np.array([[1.0, 0.0], [0.0, 2.0]]))
    with pytest.raises(ValueError):
        conservative([1.0, 0.0], [[0.0, 1.1], [0.0, 0.0]])
    with pytest.raises(ValueError):
        scores(np.zeros((1, 5, 5)), *packed, 3)
    with pytest.raises(ValueError):
        scores(np.zeros((1, 5, 5)), *packed)
    with pytest.raises(ValueError):
        truth(["aa"], "a", 0)
