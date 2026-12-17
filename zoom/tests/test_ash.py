import numpy as np
import pytest
from scipy.special import softmax

from src.ash import HEAT, MODES, RATES, TEMP, Field


def data(seed=2273, n=32, offset=0.0):
    rng = np.random.default_rng(seed)
    t = np.array([1, n, 5, 7, n - 1, n - 1])
    v = np.arange(n) < t[:, None]
    p = (rng.random(v.shape) > 0.64) & v
    p[0, 0] = True
    p[1] = True
    p[2:4] = False
    p[2, 0] = True
    p[3, 6] = True
    p[4:, 3] = True
    q = rng.random((*p.shape, 2))
    q[2, 0, :] = 0.0
    q[4, :, 1] = 0.0
    y = rng.normal(size=q.shape)
    y[~p] = np.nan
    return Field.make(q, y + offset, v, p)


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("rate", RATES)
def test_tridiagonal(seed, rate):
    state = data(seed)
    extended = state.extend(rate)
    for k, n in enumerate(state.mask.sum(1)):
        mask = state.paid[k, :n]
        d = np.diff(np.eye(n), axis=0)
        h = d.T @ d + rate * np.eye(n)
        h[mask] = np.eye(n)[mask]
        want = np.linalg.solve(h, state.correction[k, :n])
        np.testing.assert_allclose(extended[k, :n], want, atol=5.0e-10)
    assert np.abs(extended).max() <= np.abs(state.correction).max() + 1.0e-11
    assert not extended[~state.mask].any()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", (32, 384))
def test_preserve(mode, n):
    state = data(n=n)
    y = state.render(mode)
    assert np.isfinite(y).all() and not y[~state.mask].any()
    if mode != "forecast":
        assert np.array_equal(y[state.paid], state.raw[state.paid])
    if mode in ["mass", "forecast"] or mode.endswith("_mass"):
        for i, k in enumerate(state.mask.sum(1)):
            mask = state.paid[i, :k]
            target = softmax(state.mass[i, :k] / TEMP, axis=0)
            out = softmax(y[i, :k] / TEMP, axis=0)
            np.testing.assert_allclose(target[mask].sum(0), out[mask].sum(0), atol=1.0e-10)
            if mode == "mass":
                np.testing.assert_allclose(target[~mask], out[~mask], atol=1.0e-10)


@pytest.mark.parametrize("mode", (*HEAT, "mean", "mass", "nearest", "forecast"))
def test_gauge(mode):
    a = data()
    b = data(offset=3.24)
    np.testing.assert_array_equal(a.mass, b.mass)
    diff = b.render(mode) - a.render(mode)
    np.testing.assert_allclose(diff[a.mask], 3.24, atol=1.0e-8)


def test_nearest():
    v = np.full((1, 5, 2), 1.0)
    a = np.tile(np.arange(5)[None, :, None], (1, 1, 2))
    state = Field.make(v, a, np.ones((1, 5), bool), np.array([[False, True, False, True, False]]))
    np.testing.assert_allclose(state.render("nearest")[0, :, 0], [1, 1, 1, 3, 3])
    np.testing.assert_allclose(state.render("heat0_raw")[0, :, 0], [1, 1, 2, 3, 3])


def test_rejected():
    state = data()
    with pytest.raises(ValueError):
        state.render("other")
    with pytest.raises(ValueError):
        Field.make(np.ones_like(state.raw), state.raw, state.mask, state.paid & False)
    with pytest.raises(ValueError):
        Field.make(np.ones_like(state.raw), state.raw, state.mask, ~state.paid)
    with pytest.raises(ValueError):
        state.extend(0.8)
