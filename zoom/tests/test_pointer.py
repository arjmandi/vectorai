import numpy as np
import pytest
from scipy.special import logsumexp

from src.pointer import anchors, votes


@pytest.mark.parametrize("seed", range(19))
def test_best_span(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed * 3
    x = rng.normal(size=(5, n, 3))
    pred = anchors(x)
    for row, (i, j, evidence, confidence, gap, center) in zip(x, pred, strict=True):
        seq = sorted(
            [(row[a, 0] + row[b, 1], a, b + 1) for a in range(n) for b in range(a, min(n, a + 30))],
            reverse=True,
        )
        assert tuple(seq[0][1:]) == (i, j)
        assert gap == pytest.approx(seq[0][0] - seq[1][0], abs=1.0e-6)
        assert confidence <= 1.0e-5 and center <= 1.0e-5
        assert evidence == pytest.approx(logsumexp(row, axis=0).mean(), abs=1e-6)


def test_separated_and_padding():
    x = np.array([[[1.0, 8.0, 1.0], [2.0, 2.0, 3.0], [-1.0e4, -1.0e4, -1.0e4]]])
    a = anchors(x)
    assert a[0, :2].tolist() == [0, 1]
    y = np.array([[0.5, 1.0], [0.2, -0.4]])
    idx, c = votes(y, np.broadcast_to(a, (2, 2, 6)))
    assert idx.tolist() == [1, 0] and np.all(c[:, :3] <= 0.0)


def test_invalid():
    with pytest.raises(ValueError):
        anchors(np.full((2, 4, 3), np.nan))
    with pytest.raises(ValueError):
        votes(np.ones((2, 3)), np.zeros((2, 2, 6)))
