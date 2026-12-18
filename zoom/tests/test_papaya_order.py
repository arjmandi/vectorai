import numpy as np

from src.papaya_order import ORDER, PRIMARY, PRIORITY, prob, risk


def test_source_pairs_and_risk():
    p = prob(np.array([[0.9, 0.9, 0, 0, 0, 0, 0, 0], [0.4, 0, 0, 0.2, 0, 0, 0, 0]]))
    j = np.array([0, 3])
    u = np.array([0.6, 0.9])
    w = np.ones_like(p)
    w[:, 3:] = 9
    assert np.allclose(p.sum(1), [1.0, 0.6])
    assert np.allclose(risk(p, j, u, w), [0.7, 0.58])
    assert np.allclose(risk(p, j, np.ones(2), w), [0.5, 0.4])
    assert ORDER[PRIORITY] == PRIMARY and len(set(ORDER)) == 432


def test_compact_roundoff():
    p = prob(np.array([[[0.7, 0.300000061, 0, 0, 0, 0, 0, 0]]]))
    assert np.allclose(p.sum(-1), 1.0, rtol=0.0, atol=1.0e-14)
