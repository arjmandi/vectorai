import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import softmax

from src.council import (
    FITS,
    FOUR,
    STEPS,
    WIDTH,
    K,
    Proposal,
    decide,
    design,
    features,
    fit,
    loss,
    scale,
    trajectory,
)
from src.council_routes import STOPS, options, route, select, thresholds


def sample(seed, n):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, STEPS, K, 4))
    z -= z.mean(3, keepdims=True)
    return z, rng


@pytest.mark.parametrize("mode", FITS)
def test_solution_and_training(mode):
    z, r = sample(15, 9)
    x, vote = features(z, scale(z))
    t = r.integers(0, 4, len(z))
    p = design(x, mode)
    w = r.normal(size=(STEPS, p.shape[-1])) / 4
    v = trajectory(p, w, mode)
    initial = np.full(4, 0.25)
    for j in range(STEPS):
        if mode == "local":
            initial = np.full(4, 0.25)
        g = p[0, j] @ w[j]
        actual = solve_ivp(
            lambda t, a, g=g: a * (g - a @ g), (0.0, 1.0), initial, rtol=1.0e-11, atol=1.0e-13
        )
        initial = actual.y[:, -1]
        assert np.allclose(initial, softmax(v[0, j]), rtol=1.0e-8, atol=1.0e-10)
    flow = (p * w[None, :, None, :]).sum(3)
    assert np.allclose(v, flow if mode == "local" else flow.cumsum(1))
    value, grad = loss(w.ravel(), p, np.eye(4)[t], mode)
    d = r.normal(size=w.size)
    a, b = [loss(w.ravel() + h * d, p, np.eye(4)[t], mode)[0] for h in (-1.0e-6, 1.0e-6)]
    assert np.isclose((b - a) / 2.0e-6, grad @ d, atol=1.0e-7)
    theta, info = fit(x, t, mode)
    assert theta.shape == w.shape and info["value"] < value and info["gradient"] < 1.0e-5
    k, _ = decide(v, vote)
    assert np.take_along_axis(vote, k[..., None], axis=2).all()


def test_mask():
    v = np.array([[[1.0, 5.0, 4.0, 6.0]]])
    ok = np.array([[[1, 0, 1, 0]]], bool)
    k, s = decide(v, ok)
    assert k.item() == 2 and s.item() < 0.0
    z, r = sample(64, 3)
    z[0, 0, :, 0:2] = 8.0
    x, vote = features(z, np.ones((STEPS, K)))
    assert np.array_equal(vote[0, 0], [1, 0, 0, 0])
    assert np.max(abs(x.mean(2))) < 1.0e-11


@pytest.mark.parametrize("mode", FITS)
def test_every_prefix(mode):
    z, r = sample(19, 5)
    norms = scale(z)
    w = r.normal(size=(STEPS, WIDTH * (2 if mode == "path" else 1)))

    def predict(a):
        v, mask = features(a, norms)
        return decide(trajectory(design(v, mode), w, mode), mask)

    c, g = predict(z)
    for j in range(1, STEPS):
        y = z.copy()
        y[:, j:] = r.normal(size=y[:, j:].shape) * 100.0
        other, b = predict(y)
        assert np.array_equal(c[:, :j], other[:, :j]) and np.array_equal(g[:, :j], b[:, :j])


@pytest.mark.parametrize("seed", range(19))
def test_grid(seed):
    z, r = sample(seed, 11)
    a = z[:, :, 0].argmax(2)
    gap = r.integers(-1, 4, size=a.shape).astype(float)
    head = np.arange(1, STEPS + 1) * FOUR
    offer = Proposal("raw", a, gap, head, np.full(STEPS, FOUR), False)
    p = dict(
        unit=r.integers(10**10, 10**11, len(z)),
        human=r.integers(0, 4, len(z)),
        teacher=r.integers(0, 4, len(z)),
        hard=r.random(len(z)) < 0.5,
    )
    for first in range(STEPS):
        g, y = thresholds(p, offer, first)
        data = options(p, offer, first)
        assert np.array_equal(g, np.unique(gap[:, first:])[::-1])
        for h, x in zip(g, y, strict=True):
            k, v = route(p, offer, first, h)
            assert np.array_equal(x, v.sum(0))
            direct = [next((j for j in range(first, STEPS) if row[j] >= h), STEPS) for row in gap]
            assert k.tolist() == direct and np.array_equal(v, data[np.arange(len(k)), k])
        assert data[0, first, 0] == p["unit"][0] * STOPS[first] + FOUR
    assert len(list(select(p, offer))) == 3
