from itertools import product

import numpy as np
import pytest

from src.bary_law import norm2, system
from src.bary_refine import anchor, clipped_sum, refine


def exhaustive(u, d, v, lower, h):
    """Enumerate active lower and upper sets for one column."""
    value, best = None, float("inf")
    target = d @ v
    for states in product((-1, 0, 1), repeat=len(u)):
        states = np.array(states)
        z = np.where(states < 0, lower, np.where(states > 0, h, u))
        if not np.isfinite(z).all():
            continue
        free = states == 0
        if free.any():
            z[free] += (target - d @ z) / d[free].sum()
        if abs(d @ z - target) > 1e-10 or np.min(z - lower) < -1e-10 or np.min(h - z) < -1e-10:
            continue
        score = d @ ((z - u) ** 2)
        if score < best:
            best, value = score, z
    return value


@pytest.mark.parametrize("seed", range(19))
def test_scalar_projection(seed):
    rng = np.random.default_rng(seed)
    shape = (4, 3)
    v = rng.normal(size=shape)
    u = rng.normal(size=shape) * 5.0
    d = rng.uniform(0.1, 3.0, size=(shape[0], 1))
    low = v - rng.uniform(size=shape)
    high = v + rng.uniform(size=shape)
    high[:, 0] = np.inf
    if seed % 3 == 0:
        low[:, 0] = v[:, 0]
    if seed % 4 == 0:
        high[:, 1] = v[:, 1]
    result = clipped_sum(u, d, v, low, high)
    for k in range(shape[1]):
        expected = exhaustive(u[:, k], d[:, 0], v[:, k], low[:, k], high[:, k])
        np.testing.assert_allclose(result[:, k], expected, atol=2e-10)
    np.testing.assert_allclose(d.T @ result, d.T @ v, atol=2e-12)


def instance(seed):
    rng = np.random.default_rng(seed)
    p = np.exp(rng.normal(size=(28, 15)) * 2.0)
    p[:, 0] = 0
    p /= p.sum(axis=1, keepdims=True)
    return system(p, rng.normal(size=(15, 5)), [0, 1, 3, 7, 9, 10])


@pytest.mark.parametrize("rule", ("free", "cone", "frozen", "fixed", "moving"))
@pytest.mark.parametrize("seed", range(8))
def test_conservation_and_descent(rule, seed):
    prob = instance(seed)
    d = prob.diagonal
    initial = anchor(prob)
    prior = initial
    for z in refine(prob, 9, rule, dt=0.75):
        if rule != "cone":
            np.testing.assert_allclose(d.T @ z, d.T @ initial, atol=1e-11)
        if rule != "free":
            assert np.min(z[:, :1] - np.abs(z[:, 1:])) >= -1e-12
        if rule == "frozen":
            np.testing.assert_allclose(z[:, 0], initial[:, 0], atol=1e-12)
        drop = (1 / 0.75 - 0.5) * (d[:, 0] @ norm2(z - prior))
        assert prob.loss(z + prob.x0) + drop <= prob.loss(prior + prob.x0) + 1e-10
        assert np.all(z[0] == 0)
        prior = z


@pytest.mark.parametrize("rule", ("free", "cone", "frozen", "fixed", "moving"))
@pytest.mark.parametrize("support", ([0], [1], [0, 1]))
def test_empty_and_exact_probabilities(rule, support):
    prob = system([[0, 1], [0, 1]], np.eye(2), support)
    assert np.array_equal(list(refine(prob, 3, rule))[-1], np.zeros_like(prob.x0))


def test_guard():
    with pytest.raises(ValueError):
        clipped_sum([[1.0]], [[1.0]], [[1.0]], [[0.0]], [[0.99]])
    with pytest.raises(ValueError):
        clipped_sum([[1.0]], [[1.0]], [[1.0]], [[0.0]], [[1.0]], [[0.2]])
    for mode in ("unknown", ""):
        with pytest.raises(ValueError):
            list(refine(instance(0), 3, mode))
