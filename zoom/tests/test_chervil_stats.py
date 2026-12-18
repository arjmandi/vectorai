import numpy as np

from src.chervil_field import METHODS
from src.chervil_stats import cutoffs, fractions, pack


def test_pooled_refusal_counts():
    truth = np.array([[1, 0], [1, 1], [1, 0], [0, 0], [0, 0]], bool)
    gold = np.array([[1, 0], [0, 1], [0, 0], [0, 0], [0, 0]], bool)
    made = np.array([[1, 1], [0, 1], [1, 0], [0, 0], [1, 0]], bool)
    x = pack(["a", "a", "b", "b", "c"], truth, made[:, None], gold[:, None], np.zeros((5, 1), bool))
    y = x.reshape(3, 2, 6).sum(0)
    assert y.tolist() == [[5, 3, 3, 1, 1, 0], [5, 1, 2, 1, 1, 0]]
    assert np.allclose(fractions(y), [[100 / 3, 40.0, 20.0], [200 / 3, 80.0, 20.0]])
    q = len(METHODS)
    scores = np.broadcast_to(np.array([1.0, 2.0, 3.0, 1.0, 0.0])[:, None, None], (5, q, 2))
    t = cutoffs(
        scores,
        truth,
        np.broadcast_to(made[:, None], scores.shape),
        np.broadcast_to(gold[:, None], scores.shape),
    )
    assert np.all(t == [1.0, 2.0])
