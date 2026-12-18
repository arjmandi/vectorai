from types import SimpleNamespace

import numpy as np

from src.kapok_decide import METHODS, L
from src.kapok_response import Response
from src.kapok_scoring import LOSS, decision, emissions, losses, select, thresholds


def test_raw_hit():
    bank = SimpleNamespace(
        counts=np.array([1, 1]),
        orig=np.array([[[1, 2]], [[13, 19]]]),
        words=np.array([[[1, 2]], [[11, 17]]]),
        support=np.array([1, 3]),
        cost=np.array([1, 55]),
    )
    truth = SimpleNamespace(text=(((13, 19),),), long=(), short=(((13, 19),),))
    k = len(METHODS)
    idx = np.arange(k) % 2
    raw, _, good = decision(
        bank,
        truth,
        (idx, np.zeros((k, 2)), np.zeros((2, L)), np.array([[1, 2], [5, 60]]), bank.support),
    )
    assert good.tolist() == [False, True]
    assert not raw[0].any()
    assert raw[1].tolist() == [True, False, False, True, True]


def test_wins_and_ties():
    rng = np.random.default_rng(16)
    n = 21
    m = len(METHODS)
    hits = np.zeros((n, m, 5), bool)
    loss = np.ones((L, len(LOSS)))
    hits[0, 6, [0, 3, 4]] = 1
    hits[0, 4, [0, 3, 4]] = 1
    hits[1, 6, 0] = 1
    hits[1, 5, 0] = 1
    loss[4, 0] = 0
    loss[10, 0] = 0.5
    wins, t = select(hits, loss)
    assert wins[:3] == [6, 10, 16] and len(t) == L
    scores = rng.integers(0, 4, (n, m, 2)).astype(float)
    verdict = np.zeros((n, 2), bool)
    verdict[0] = 1
    cut = thresholds(scores, hits, 2)
    output = emissions(hits, scores, cut, verdict, np.zeros(n, bool))
    assert output.shape == (n, m * 4, 3) and output[0, 1::2, 1].all()
    assert not output[:, :, 2].any() and not output[:, 0, 0].any()
    for k in (4, 5, 6):
        actual = output[:, 4 * k, 1].sum() / (2 + output[:, 4 * k, 0].sum())
        oracle = max(
            (hits[:, k, 0] & (scores[:, k, 0] >= x)).sum() / (2 + (scores[:, k, 0] >= x).sum())
            for x in range(5)
        )
        assert np.isclose(actual, oracle)


def test_losses():
    geom = Response(
        np.array([0, 2, 4]), np.array([3, 5, 1, 1]), np.array([[0, 1], [9, 20], [0, 2], [95, 119]])
    )
    y = np.array([1, 0, 0, 0])
    x = np.zeros((4, L))
    v = losses(x, geom, y)
    assert v.shape == (L, len(LOSS)) and np.all(v > 0)
    np.testing.assert_allclose(v[:, 0], np.log(3))
    np.testing.assert_allclose(v[:, -1], np.log(2) * 2)
