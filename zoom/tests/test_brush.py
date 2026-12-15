from math import comb

import numpy as np
import pytest

from src.brush import MODELS, Artist, Drawing, artificial, basis, features, gauss, teachings
from src.review_gradient import evaluate


@pytest.mark.parametrize("width", [1, 2, 5, 8, 19, 32, 49])
def test_antiderivative(width):
    p = artificial(5, seed=5)
    y = p[:, :-1, None] * np.random.default_rng(width).random((len(p), 32, width))
    fit = Drawing(y)
    t, w = gauss((width + 1) // 2)
    assert np.allclose(basis(t, width).sum(-1), 1)
    assert np.allclose(basis(t, width).T @ w, np.full(width, 1 / width))
    assert np.allclose(np.einsum("ntm,t->nm", fit.gradient(t), w), fit.integral())
    assert np.allclose(fit.trajectory([0, 1])[:, 0], 0)
    assert np.allclose(fit.trajectory([0, 1])[:, 1], fit.integral())
    g = fit.gradient(t)
    z = fit.trajectory(t)
    assert np.all(g >= 0) and np.all(g <= p[:, None, :-1] + 1e-14)
    assert np.all(z >= 0) and np.all(z <= p[:, None, :-1] + 1e-14)
    dt = 1e-6
    assert np.max(abs((fit.trajectory(t + dt) - fit.trajectory(t - dt)) / (2 * dt) - g)) < 2e-8


@pytest.mark.parametrize("key", MODELS)
@pytest.mark.parametrize("seed", range(7))
def test_symmetry(key, seed):
    g = np.random.default_rng(seed)
    p = artificial(6, seed % 2 == 1, seed)
    p[0] = 1 / 33
    alone = key == "isolated"
    _, x, a = features(p, alone)
    params = {}

    def dense(name, n, k):
        params[name + ".weight"] = g.normal(0, 0.1, (k, n)).astype("f")
        params[name + ".bias"] = g.normal(0, 0.1, k).astype("f")

    if not alone:
        dense("context", a.shape[1], 32)
    dense("first", x.shape[2] + (0 if alone else 32), 48)
    dense("second", 48, 48)
    dense("head", 48, MODELS[key])
    artist = Artist(key, params)
    u = artist.draw(p).rates
    assert np.max(np.ptp(u[0], axis=0)) < 1e-8
    perm = g.permutation(32)
    order = np.r_[perm, 32]
    v = artist.draw(p[:, order]).rates
    assert np.allclose(u[:, perm, :], v, atol=2e-8)
    q = p.copy()
    q[:, :-1] *= 0.333
    q[:, -1] = 1 - q[:, :-1].sum(1)
    assert np.allclose(0.333 * u, artist.draw(q).rates, atol=2e-8)
    p[:, :-1] = 0
    p[:, -1] = 1
    assert np.max(artist.draw(p).rates) == 0


@pytest.mark.parametrize("seed", range(29))
def test_exact_coefficients(seed):
    g = np.random.default_rng(seed)
    m = seed % 6 + 1
    p = g.dirichlet(np.ones(m + 1), size=3)
    a = g.dirichlet(np.ones(3), size=(len(p), m))
    b = g.dirichlet(np.ones(3), size=(len(p), m))
    mask = ((np.arange(2**m)[:, None] >> np.arange(m)) % 2).astype(float)
    v, _ = evaluate(p, a, b, mask, k=min(m, 4))
    c = np.empty((len(p), m, m))
    for j in range(m):
        for k in range(m):
            ii = np.flatnonzero((mask.sum(1) == k) & (mask[:, j] == 0))
            c[:, j, k] = (v[:, ii + 2**j] - v[:, ii]).sum(1) / comb(m - 1, k)
    assert np.min(c) > -1e-12 and np.max(c - p[:, :-1, None]) < 1e-12
    t, w = teachings()
    value, gradient = evaluate(p, a, b, np.broadcast_to(t[:, None], (len(t), m)), k=min(m, 4))
    assert np.allclose(Drawing(c).gradient(t), gradient, atol=1e-11)
    assert np.allclose(Drawing(c).trajectory(t).sum(-1), value - value[:, [0]])
    assert np.allclose(np.einsum("ntm,t->nm", gradient, w), c.mean(-1))


def test_bad():
    with pytest.raises(ValueError):
        basis([1.2], 8)
    with pytest.raises(ValueError):
        features(np.ones((4, 33)))
    with pytest.raises(ValueError):
        Artist("unknown", {})
