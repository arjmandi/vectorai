from itertools import chain

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.subview import Pieces


@pytest.mark.parametrize("seed", range(240))
def test_exact_intervals(seed):
    g = np.random.default_rng(seed + 144)
    n = int(g.integers(1, 17))
    alpha = int(g.integers(1, 12))
    w = g.integers(0, 11, n)
    x = [g.integers(0, alpha, i).tolist() for i in w]
    y = g.integers(0, alpha, int(g.integers(0, 80))).tolist()
    s = Pieces.strings(x, y)
    assert np.array_equal(s.lengths, w)
    truth = np.zeros_like(s.d)
    for i in range(n):
        for j in range(i, n):
            terms = list(chain.from_iterable(x[i : j + 1]))
            truth[i, j] = LCSseq.similarity(terms, y)
    assert np.array_equal(s.responses(), truth)
    assert s.total == truth[0, -1]
    assert np.array_equal(s.start, np.diff(truth[0], prepend=0))
    assert np.array_equal(s.end, -np.diff(truth[:, -1], append=0))
    for i in range(n):
        for j in range(i + 1, n):
            assert (
                s.d[i, j] == truth[i, j - 1] + truth[i + 1, j] - truth[i, j] - truth[i + 1, j - 1]
            )
    cut = np.r_[0, np.flatnonzero(g.random(n - 1) > 0.55) + 1, n]
    a = s.merge(np.diff(cut))
    b = Pieces.strings(
        [list(chain.from_iterable(x[i:j])) for i, j in zip(cut[:-1], cut[1:], strict=True)], y
    )
    assert np.array_equal(a.h, b.h)
    assert np.array_equal(a.d, b.d)
    v = g.random(n)
    h, r = s.value_and_gradient(v)
    for i in range(n):
        e = v.copy()
        e[i] = 1 - v[i]
        h2, _ = s.value_and_gradient(e)
        assert h2 == pytest.approx(h + (1 - 2 * v[i]) * r[i])
    k = g.integers(n)
    assert s.value_and_gradient(v * (np.arange(n) < k))[1][k] >= -1e-10
    assert s.value_and_gradient(v * (np.arange(n) > k))[1][k] >= -1e-10


def test_a_hole_changes_the_question():
    f = Pieces.strings(["a", "a", "a"], "a")
    assert f.value_and_gradient([1, 0, 1])[0] == 2
    assert f.value_and_gradient([1, 0, 1])[1][1] == -1
    assert f.total == 1
    assert Pieces.strings(["a", "a"], "a").total == 1


def test_check():
    with pytest.raises(ValueError):
        Pieces.strings([], [])
    with pytest.raises(ValueError):
        Pieces.from_terms([0], [0], [0])
    x = Pieces.strings(["a", "b"], "ab")
    with pytest.raises(ValueError):
        x.merge([1])
    with pytest.raises(ValueError):
        x.value_and_gradient([1, 0.3, 1])
    with pytest.raises(ValueError):
        x.value_and_gradient([1, -0.1])
    with pytest.raises(ValueError):
        Pieces(x.lengths, x.h, np.ones((2, 2)))
    with pytest.raises(ValueError):
        Pieces(x.lengths, x.h, np.array([[0, 2], [0, 0]]))
