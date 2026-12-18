from types import SimpleNamespace

import numpy as np

from src.lavender_fit import Supervision
from src.palmetto import WHOLE
from src.palmetto_options import MENU
from src.palmetto_solve import kernel_fit, models, quadratic


def test_unpenalized_intercept_matches_explicit_history_polynomial():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(28, WHOLE))
    q = rng.normal(size=(12, WHOLE))
    x[:, 7:] = q[:, 7:] = 0.0
    y = np.r_[np.arange(len(x) - 1) % 3, -1]
    truth = np.eye(3)[y[:-1]]

    def feature(a):
        u = a[:, :7] / WHOLE**0.5
        return np.c_[u, (u[:, :, None] * u[:, None, :]).reshape(len(u), -1)]

    a = feature(x[:-1])
    v = feature(q)
    np.testing.assert_allclose(quadratic(x[:-1], q), a @ v.T, atol=1.0e-13)
    b = v - a.mean(0)
    a = a - a.mean(0)
    for rho, got, _ in kernel_fit(x, SimpleNamespace(y=y), q):
        w = np.linalg.solve(
            a.T @ a + rho * len(a) * np.eye(a.shape[1]), a.T @ (truth - truth.mean(0))
        )
        np.testing.assert_allclose(got, b @ w + truth.mean(0), atol=1.0e-11, rtol=0.0)


def test_all_estimates_preserve_repeated_observations():
    rng = np.random.default_rng(27)
    n = 48
    y = np.arange(n) % 3
    g = np.arange(n) // 3
    group = (g[:, None] * 3 + np.arange(3)).ravel()
    target = Supervision(np.repeat(y, 3), group, rng.permutation(group))
    z = rng.normal(size=(n, 4, 11, 3))
    test = z[:3].copy()
    test[:, 2:] = test[:, 1:2]
    v = np.tile([0, 8, 8, 8], (len(test), 1))
    w = np.tile([0, 8, 11, 14], (n, 1))
    choices = []
    for s, observed, row in models((z, w), target, (test, v)):
        assert observed.shape == (len(v), 4, 3) and np.isfinite(observed).all()
        assert (observed.argmax(2)[:, 1:] == observed.argmax(2)[:, 1:2]).all()
        assert np.max(np.abs(np.diff(observed[:, 1:], axis=1))) < 1.0e-8
        assert row["name"] == s.tag and len(row["parameters"]) == 64
        choices.append(s)
    assert tuple(choices) == MENU[14:]
