import numpy as np
import pytest

from src.waves import dense, sparse_top, trace


@pytest.mark.parametrize("seed", range(35))
def test_largest_sparse_agrees_with_dense(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed * 3
    x = rng.random((n, 3)) * rng.binomial(1, 0.15, (n, 3))
    pos = np.flatnonzero(x.sum(1))
    scores = dense(*x.T)
    for k in [1, min(3, n), min(8, n), n]:
        where, values, _ = sparse_top(n, pos, x[pos], k)
        ids = np.argsort(-scores, kind="stable")[:k]
        np.testing.assert_allclose(values, scores[ids], rtol=1.0e-10, atol=1.0e-13)
        assert np.array_equal(where, ids)


def test_empty_domain_and_limits():
    z = sparse_top(20, [], np.empty((0, 3)), 5)
    assert np.array_equal(z[0], np.arange(5))
    with pytest.raises(ValueError):
        sparse_top(4, [2, 1], np.ones((2, 3)))
    with pytest.raises(ValueError):
        sparse_top(4, [1], np.array([[2, -1, 1.0]]))
    with pytest.raises(ValueError):
        trace(np.ones(2), 0)
    with pytest.raises(ValueError):
        dense([1, -0.01], [1, 1])


def test_flow_intervals():
    left = trace([0.0, 1.0, 0.0, 0.0, 0.0], 2.0)
    np.testing.assert_allclose(left, [0.0, 1.0, 2**-0.5, 0.5, 2**-1.5])
    x = np.array([0, 2, 0, 0, 0, 0, 4], dtype=float)
    y = x[::-1]
    z = dense(x, y)
    assert min(np.diff(z[1:-1], n=2)) > 0.0
