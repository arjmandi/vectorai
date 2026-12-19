import numpy as np
from scipy.optimize import approx_fprime
from scipy.special import logsumexp

from src.begonia_fit import METHODS, WIDTHS, Terms, objective
from src.lavender_fit import Supervision


def test_atomic_comparisons_and_unsupported_rows():
    r = np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7], [9.1, -9.2]])
    y = np.array([0, 1, 2, -1])
    v, g = Terms.make(y, np.array([0, 0, 2, 2])).risk(r)
    assert np.isclose(v, logsumexp([0, 0.2, 0.5]) + logsumexp([0, -0.6, -0.7]))
    assert (g[3] == 0).all() and g[0, 1] == g[1, 0] == 0 and max(g[2]) < 0
    v, g = Terms.make(y).risk(r)
    assert np.isclose(v, np.logaddexp([0.2, 0.5, -0.6, -0.7], 0.0).sum())
    assert np.isfinite(Terms.make(y, np.zeros(4, int)).risk(1e6 * r)[0])


def test_likelihoods_gradients_and_intercepts():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((12, 4))
    x[:, -1] = 1.0
    y = Supervision(np.tile([0, 1, 2, -1], 3), np.repeat([0, 1, 2], 4), np.tile(np.arange(4), 3))
    for label in METHODS:
        func = objective(x, y, label, 0.1)
        w = rng.normal(size=WIDTHS[label] * x.shape[1])
        grad = approx_fprime(w, lambda t, fun=func: fun(t)[0], 1e-7)
        assert np.allclose(grad, func(w)[1], rtol=1e-5, atol=2e-7)
        bias = WIDTHS[label]
        g = objective(x, y, label, 0.0)(w)[1]
        assert np.array_equal(g[-bias:], func(w)[1][-bias:])
