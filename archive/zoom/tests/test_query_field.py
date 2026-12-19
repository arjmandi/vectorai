from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from src.query_field import Dynamics, compare, scatter, unit


@pytest.mark.parametrize(
    "seed,penalty,emphasis,identity",
    list(product(range(5), (0.0, 0.1), (0.0, 0.5, 1.0), (False, True))),
)
def test_integrates(seed, penalty, emphasis, identity):
    rng = np.random.default_rng(seed)
    n = 4 if seed % 2 else 9
    x = rng.normal(size=(n, 4))
    y = rng.normal(size=(n, 4 if identity else 3))
    shape = scatter([rng.normal(size=(6, y.shape[1])), rng.normal(size=(8, y.shape[1]))])
    a = Dynamics.fit(x, y, shape, identity)
    m = np.eye(len(shape)) * (1 - emphasis) + emphasis * shape
    before = x - x.mean(0)
    target = y - y.mean(0)

    def f(t, z):
        w = z.reshape(a.initial.shape)
        return (-before.T @ (before @ w - target) @ m - penalty * (w - a.initial)).ravel()

    t = 0.13
    ref = solve_ivp(f, (0, t), a.initial.ravel(), rtol=1.0e-10, atol=1.0e-12).y[:, -1]
    result = a.answer(t, penalty, emphasis)
    np.testing.assert_allclose(result.w.ravel(), ref, rtol=1.0e-9, atol=1.0e-10)
    np.testing.assert_allclose((x @ result.w + result.b).mean(0), y.mean(0), atol=1.0e-12)
    if penalty:
        limiting = a.answer(np.inf, penalty, emphasis)
        np.testing.assert_allclose(f(t, limiting.w.ravel()), 0, atol=1e-10)
    prediction = result.compact().apply(x)
    np.testing.assert_array_equal(prediction[:2], result.compact().apply(x[:2]))


@pytest.mark.parametrize("seed", range(19))
def test_comparison_error(seed):
    rng = np.random.default_rng(seed)
    t = [rng.normal(size=(6, 4)), rng.normal(size=(4, 4))]
    hold = [a.copy() for a in t]
    m = scatter(t)
    for a, b in zip(t, hold, strict=True):
        np.testing.assert_array_equal(a, b)
    shifted = [z + rng.normal(size=(1, z.shape[1])) for z in t]
    np.testing.assert_allclose(scatter(shifted), m, atol=1.0e-12)
    x, y = unit(rng.normal(size=(5, 4))), unit(rng.normal(size=(5, 4)))
    score = compare(x, y, m)
    variance = 0.0
    total = 0.0
    for block in t:
        e = (x - y) @ block.T
        variance += np.square(e[:, None, :] - e[:, :, None]).sum() / len(block) / 2 / len(x)
        total += np.square(block - block.mean(0)).sum()
    assert np.isclose(variance * 4 / total, score["weighted"])
    assert np.isclose(score["square"], 2 - 2 * score["cosine"])


def test_invalid():
    x = np.arange(20.0).reshape(5, 4)
    for z in (np.eye(3), -np.eye(4), np.zeros((4, 2))):
        with pytest.raises(ValueError):
            Dynamics.fit(x, x, z)
    a = Dynamics.fit(x, x, np.eye(4))
    with pytest.raises(ValueError):
        a.answer(-0.2, 0.01, 0.5)
    with pytest.raises(ValueError):
        scatter([np.ones((2, 4))])
