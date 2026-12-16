from itertools import product

import numpy as np
import pytest

from src.snell import Loss, curve, forest, hindsight, integrated, tails, tree_value


def test_information():
    y = np.array([[0, 1], [0, -1.0]])
    z, err = forest(y, [[0, 0], [0, 1]], [0.5, 0.5])
    np.testing.assert_allclose(z, [[1 / 3, 1], [1 / 3, 0]])
    assert np.abs(err).max() < 2e-15
    hidden, _ = forest(y, [[0, 0], [0, 0]], [0.5, 0.5])
    assert np.abs(hidden).max() < 1e-14
    assert np.allclose(hindsight(y), [[0.5, 0.5], [0, 0]])


def test_information_leak():
    y = np.array([[0, 1], [0, -1.0]])
    with pytest.raises(ValueError):
        forest(y, [[0, 0], [1, 0]], [0.5, 0.5])
    with pytest.raises(ValueError):
        forest(y, [[0, 0], [0, 1]], [0.5, 0.5], predicted=np.eye(2))
    with pytest.raises(ValueError):
        forest(y, [[0, 0], [0, 1]], [0.5, 0.5], fees=[[1, 1], [2, 1]])


@pytest.mark.parametrize("seed", range(6))
def test_loss(seed):
    rng = np.random.default_rng(seed)
    n = 48
    loss = Loss(rng.normal(size=n), rng.random((n, 7)), rng.uniform(0.1, 3, (n, 8)))
    t = rng.random(n)
    step = 1e-6
    g, h = loss.gradient(t)
    fd = (loss.values(t + step) - loss.values(t - step)) / (2 * step)
    dd = (loss.gradient(t + step)[0] - loss.gradient(t - step)[0]) / (2 * step)
    assert np.max(np.abs(g - fd)) < 1e-7 and np.max(np.abs(h - dd)) < 1e-7
    w = rng.random(n)
    assert abs(np.average(loss.gradient(loss.constant(w))[0], weights=w)) < 1e-12


@pytest.mark.parametrize("seed", range(12))
def test_forest(seed):
    rng = np.random.default_rng(seed)
    n, m = 16, 5
    y = rng.normal(size=(n, m))
    group = np.array([np.arange(n) // (2**j) for j in reversed(range(m))]).T
    mass = rng.random(n)
    mass /= mass.sum()
    fees = np.column_stack([rng.uniform(0.1, 2, n)[g] for g in group.T])
    z = np.column_stack([np.maximum(0, rng.normal(size=n)[g]) for g in group.T])
    exact, err = forest(y, group, mass, fees)
    assert abs(err).max() < 3e-13
    _, defect = forest(y, group, mass, fees, z)
    q, v = map(tails, (exact, z))
    for p in np.r_[np.linspace(0, 1, 6), q.ravel()[::6]]:
        alt = tree_value(y, group, mass, p, fees)
        r = y - p * fees
        assert np.isclose(alt, mass @ np.sum((q > p) * r, axis=1))
        regret = alt - mass @ np.sum((v > p) * r, axis=1)
        assert -1e-11 <= regret <= mass @ np.sum(((q > p) != (v > p)) * abs(defect), axis=1) + 1e-11
    area = mass @ np.sum((q - v) * (y - 0.5 * fees * (q + v)), axis=1)
    assert -1e-11 <= area <= 0.5 * mass @ np.sum(defect**2 / fees, axis=1) + 1e-11


def test_enumerated_paths():
    y = np.array(list(product([-1.0, 0.0, 1.0], repeat=6)))
    q = hindsight(y)
    z = np.c_[np.zeros(len(y)), np.cumsum(y, 1)]
    p = np.arange(0, 1.05, 0.05)
    reads, net = curve(y, q, p)
    for x, n, v in zip(p, reads, net, strict=True):
        attainable = np.max(z - x * np.arange(7), axis=1)
        assert np.isclose(n, (q > x).sum() / len(q))
        assert np.allclose(attainable, np.sum((y - x) * (q > x), axis=1))
        assert np.isclose(v, attainable.mean())
    boundaries = np.unique(np.r_[0, q.ravel()])
    approx = np.zeros(len(y))
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        approx += (b - a) * np.max(z - (a + b) / 2 * np.arange(7), axis=1)
    assert np.allclose(approx, integrated(y, q))


def test_bad_calls():
    with pytest.raises(ValueError):
        Loss([0, 2], [[1], [-1]])
    with pytest.raises(ValueError):
        integrated([[2, 1]], [[1, 2]])
    with pytest.raises(ValueError):
        curve([[2, 1]], [[1, 0]], [-1])
