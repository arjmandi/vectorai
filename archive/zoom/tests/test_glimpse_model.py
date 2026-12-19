import numpy as np
import pytest
from scipy.optimize import check_grad

from src.glimpse_model import Panel, design, evaluate, model, optimize
from src.glimpse_read import CAPS, FAMILIES, LOCATION, WIDTH


def groups():
    return Panel.from_groups([np.array([0, 2, 1, 1]), np.array([1, 0, 1])], [3, 2])


def test_likelihood():
    panel = groups()
    score = np.linspace(-1, 2, len(panel.owner))
    assert np.isclose(panel.mass[:4].sum(), 0.5)
    assert np.isclose(panel.mass[[2, 3]].sum(), 1 / 6)
    assert check_grad(lambda z: panel.loss(z)[0], lambda z: panel.loss(z)[1], score) < 1e-6
    assert np.isclose(panel.loss(score + 800)[0], panel.loss(score)[0])


@pytest.mark.parametrize("mode", FAMILIES)
def test_fit(mode):
    p = groups()
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(len(p.owner), WIDTH))
    raw[:, 4] = 1
    x, s = design(p, raw, mode)
    w, r = optimize(p, x, 0.003)
    assert r["converged"] and r["gradient"] < 1e-5
    assert r["loss"] < 0.4
    m = np.repeat(model(w, s)[None], len(CAPS), axis=0)
    obs = np.repeat(raw[:12].reshape(4, 1, 3, WIDTH), len(CAPS), axis=1)
    pred = evaluate(obs, mode, m)
    np.testing.assert_allclose(pred[:, 0].reshape(-1), x[:12] @ w, atol=1e-11)
    if mode == "order":
        changed = evaluate(obs, mode, m, reverse=True)
        obs[:, :, :, LOCATION:] *= -1.0
        np.testing.assert_array_equal(changed, evaluate(obs, mode, m))
