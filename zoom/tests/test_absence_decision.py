from itertools import chain

import numpy as np
import pytest

pytest.importorskip("torch")

from src.absence import Example
from src.absence_decision import GAP, MASS, MAX, Offer, propose, threshold, tune


@pytest.mark.parametrize("seed", range(140))
def test_cut(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 150)
    scores = rng.integers(-10, 6, n)
    pos, off = rng.integers(0, 2, (2, n))
    correct = pos * off * rng.integers(0, 2, n)
    cut, value = threshold(scores, correct, off, pos)

    def f(x):
        accepted = scores > x
        return float(2 * (accepted * correct).sum() / max(1, pos.sum() + (accepted * off).sum()))

    assert value == pytest.approx(f(cut))
    assert cut == max((f(x), x) for x in chain(scores, (-2 * MAX,)))[1]


@pytest.mark.parametrize("seed", range(100))
def test_peak(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(3, 30)
    text = "AbcdefghijklmnopqrstuvwxyzABCD"
    x = rng.normal(size=(1, n, 2)).astype("f")
    valid = np.ones((1, n), bool)
    valid[0, 0] = False
    left = np.arange(n)[None]
    right = left + 1
    v = propose(x, valid, left, right)[0]
    assert Offer.load(v.dump()) == v
    ref = (x - x[:, :1]).astype(float)[0]
    rank = sorted((ref[i, 0] + ref[j, 1], (i, j + 1)) for i in range(1, n) for j in range(i, n))
    assert v.best == rank[-1][1] and np.isclose(v.score(), rank[-1][0])
    assert v.answer(text, v.score()) == ""
    assert np.isclose(v.score(GAP), rank[-1][0] - rank[-2][0])
    assert np.isclose(v.score(MASS), rank[-1][0] - np.log(sum(np.exp(a) for a, b in rank)))
    assert v.answer(text, v.score() - 0.001, many=False) == text[v.best[0] : v.best[1]]
    assert len(v.spans()) >= 1


def test_two():
    a = Example("r", "Where did XXX live?", "Name", "Berlin or Rome", ("Berlin", "Rome"))
    b = Example("r", "Who knows XXX?", "Name", "It is unclear", ())
    s = Offer((10, 14), ((0, 6), (10, 14)), (1.0,))
    t = Offer((6, 13), (), (-5.0,))
    assert tune([a, b], [s, t], True) == (-5, 1.0)
    assert tune([a, b], [s, t], False)[1] == 0
    assert s.quote(a.text, True) == "Berlin Rome"
    assert s.quote(a.text, False) == "Rome"
