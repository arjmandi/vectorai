import numpy as np
import pytest

from src.lily import components
from src.lily_model import PIVOTS, fit, reduce, tasks


def test_segment_sum_and_check():
    a = np.arange(12).reshape(6, 2)
    np.testing.assert_array_equal(
        reduce(a, np.array([0, 2, 0, 3, 1, 0])),
        [[0, 0], [2, 4], [0, 0], [18, 21], [10, 11], [0, 0]],
    )
    with pytest.raises(ValueError):
        reduce(a, np.array([1, 1]))
    with pytest.raises(ValueError):
        reduce(a, np.array([7, -1]))
    assert reduce(a[:0], np.zeros(2, dtype=int)).shape == (2, 2)


def test_targets():
    q = dict(
        question=[0, 1, 2],
        mask=[2, 2, 0],
        n=[2, 2, 2],
        weight=[1.0, 0.5, 1.0],
        address=[0, 1, 1, 0, 0, 1],
        prefix=[[0, 1, -1], [1, 0, -1], [0, 1, -1]],
        ref=[2, 1, 8],
        lengths=[[1, 2], [1, 1], [0, 0]],
        empty=[[False, False], [False, False], [True, True]],
        ids=[0, 100001, 2],
        hit=[True, False, True, True],
        x=[[1.0, 3.0], [2.0, 4.0], [5.0, 7.0], [6.0, 8.0]],
        choice=np.ones((6, 3)),
    )
    f = tasks({k: np.asarray(v) for k, v in q.items()}, np.array([[0.25, 0.4], [0.6, 0.7], [0, 0]]))
    _, m, w, b = f["moment"]
    np.testing.assert_allclose(m, components([2, 2, 1, 1], PIVOTS)[0] * np.array(q["hit"])[:, None])
    np.testing.assert_allclose(w, [0.5, 0.5, 0.25, 0.25])
    np.testing.assert_array_equal(b, [0, 0, 1, 1])
    np.testing.assert_array_equal(f["length"][0], [[1.5, 3.5], [5.5, 7.5]])
    np.testing.assert_array_equal(f["direct"][1], [0.25, 0.4, 0.7, 0.6, 0, 0])

    class Probe:
        def fit(self, x, y, sample_weight):
            np.testing.assert_array_equal(x, q["x"][:2])
            np.testing.assert_array_equal(y, m[:2])
            np.testing.assert_array_equal(sample_weight, [1, 1])

        def predict(self, x, thread_count):
            np.testing.assert_array_equal(x, q["x"][2:])
            return np.ones((len(x), 6))

    test, out = fit(f["moment"], 1, Probe())
    assert test.sum() == 2 and out.shape == (2, 6)
    with pytest.raises(ValueError):
        fit(f["moment"], 2, Probe())
