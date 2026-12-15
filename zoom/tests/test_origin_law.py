from itertools import product

import numpy as np
import pytest
from scipy.special import expit

from src.origin_features import first, sample
from src.origin_law import Recipe, corrected, evaluate, event_model, events, grid, mixed


def inputs(seed):
    rng = np.random.default_rng(seed)
    n, m = 11, 16
    x = {k: rng.normal(-1.0, 1.5, (n, m)) for k in ("hazard", "prior", "independent", "later")}
    x.update({k: rng.normal(-2, 3, (n, m, m)) for k in ("link", "given")})
    return x


@pytest.mark.parametrize("seed", range(19))
def test_positive(seed):
    x = inputs(seed)
    a, miss = events(x["hazard"])
    p = expit(x["hazard"])
    z = np.ones(len(p))
    for j in range(p.shape[1]):
        np.testing.assert_allclose(z * p[:, j], a[:, j], rtol=2e-14)
        z *= 1 - p[:, j]
    np.testing.assert_allclose(z, miss, rtol=2e-14)
    prev = 0
    for m in (1, 2, 8, 64, 256, 2**20):
        e, rest = events(x["hazard"], m)
        assert e.min() >= 0 and np.all(rest >= prev - 1e-14) and np.all(rest <= miss + 1e-14)
        prev = rest
    np.testing.assert_allclose(e, a, atol=2e-6)


@pytest.mark.parametrize(
    "law,model,d,limit",
    tuple(
        product(
            ("prior", "hazard", "independent", "first", "uniform"),
            ("given", "link"),
            (1, 4, 16),
            (0.0, 1.0, 3.0),
        )
    ),
)
def test_predict(law, model, d, limit):
    x = inputs(d)
    s = Recipe(law, model, d, 1.5, limit, 0.25)
    a = event_model(x, law)
    p = a.copy()
    for j in range(a.shape[1]):
        for i in range(j):
            z = x["later"][:, j]
            delta = 1.5 * (x[model][:, i, j] - z) if i < d else 0
            v = expit(z + (np.clip(delta, -limit, limit) if limit else delta))
            p[:, j] += a[:, i] * v
    np.testing.assert_allclose(evaluate(x, s), mixed(p, x["prior"], 0.25), atol=1.0e-12)
    all_depths = dict(grid(x, a, model, 1.5, limit, (0, 1, 2, 3, 7, 9, 13, 16, d)))
    np.testing.assert_allclose(all_depths[d], p, atol=1e-14)


@pytest.mark.parametrize("seed", range(16))
def test_sampling(seed):
    rng = np.random.default_rng(seed)
    y = rng.uniform(size=512) < 0.003
    i = first(y)
    assert i == min(np.flatnonzero(y), default=512)
    ids, w = sample(y, rng)
    assert set(np.flatnonzero(y)) <= set(ids)
    assert np.isclose(w.sum(), len(y))
    assert np.dot(w, y[ids]) == y.sum()


def test_exhaustive_disjoint_events():
    n = 6
    rng = np.random.default_rng(433)
    y = np.array(list(product((False, True), repeat=n)))
    prob = rng.exponential(size=len(y))
    prob /= prob.sum()
    i = np.array([first(row) for row in y])
    a = np.bincount(i, prob)
    z = np.zeros((n, n))
    for k in range(n):
        z[k, k + 1 :] = (prob[i == k] @ y[i == k, k + 1 :]) / a[k]
    prediction = a[:n] + a[:n] @ z
    np.testing.assert_allclose(prediction, prob @ y)
    p = a[:n] / a[::-1].cumsum()[::-1][:n]
    root, miss = events((np.log(p) - np.log(1 - p))[None, :])
    np.testing.assert_allclose(root[0], a[:n])
    assert np.isclose(miss, a[n])


def test_reject():
    for s in (
        {"depth": -1},
        {"beta": 0},
        {"limit": -1},
        {"alpha": -1},
        {"law": "other"},
        {"model": "direct"},
        {"depth": 0},
    ):
        with pytest.raises(ValueError):
            Recipe(**s)
    with pytest.raises(ValueError):
        events(np.array([[np.inf]]))
    with pytest.raises(ValueError):
        corrected(0.0, -0.1, 1.0, np.inf)
    with pytest.raises(ValueError):
        mixed(np.array([1.01]), np.array([0.1]), 0.5)
