import numpy as np
from machine import profiles, summary, writer


def test_weights():
    groups = np.array(["alpha"] * 4 + ["charlie"] * 7 + ["bravo"] * 8)
    w = summary.weights(groups, draws=500)
    for k in np.unique(groups):
        np.testing.assert_allclose(w[:, groups == k].sum(1), (groups == k).mean())
    np.testing.assert_allclose(w.sum(1), 1)


def test_select_each_draw():
    x = np.array([0.6, 0.6])
    r = np.array([[0.4, 0.9], [0.9, 0.4]])
    weights = np.repeat(np.eye(2), 100, axis=0)
    out = summary.contrast(x, r, ["a", "b"], weights)
    assert np.isclose(out["gain_pp"], 5)
    assert np.isclose(out["adjusted_upper"], -20)
    assert out["pass_both"] == 0


def test_positive_sign():
    x = np.array([0.6, 0.6])
    r = np.array([[0.7, 0.9], [0.7, 0.9]])
    out = summary.contrast(x, r, ["a", "b"], np.repeat(np.eye(2), 100, axis=0))
    assert np.isclose(out["adjusted_lower"], 10)
    assert out["pass_both"] == 1


def test_descriptive_choices():
    rng = np.random.default_rng(42)
    a = {}
    choice = {}
    n = 135
    for f in writer.FAMILIES:
        options = writer.library(f)
        a[f] = {"loss": rng.random((n, len(options), len(profiles.NAMES)))}
        choice[f] = rng.integers(len(options), size=(n, len(profiles.NAMES), 4))
    rows = summary.comparisons(a, choice, summary.weights(["g"] * n, draws=100))
    assert len(rows) == 20
    a0 = a["ode"]["loss"][:, :, 0]
    assert np.isclose(rows[0]["rival_pct"], 100 * a0.mean(axis=0).min())
    assert np.isclose(rows[0]["joint_pct"], 100 * a0[np.arange(n), choice["ode"][:, 0, 3]].mean())
