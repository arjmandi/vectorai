from itertools import product

import numpy as np
import pytest

from src.damage import f1, loss
from src.jury import bases, changes, choose, potential, project


def distances(answers):
    return np.array([[loss(a, b) for b in answers] for a in answers], float)


@pytest.mark.parametrize("n,count", [(1, 0), (2, 2), (3, 18), (4, 200)])
def test_bases(n, count):
    assert len(bases(n)[-1]) == count


def test_cycle():
    raw = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
    np.testing.assert_array_equal(potential(raw), [0, 0, 0])
    x = np.array([0.3, 1, 0.2])
    np.testing.assert_allclose(potential(raw + changes(x)), x - x.mean())
    with pytest.raises(ValueError):
        potential(raw + 0.001)


def test_orientation_and_snap():
    # A null bag is never better than a real one.
    d = distances([(), "a"])
    np.testing.assert_allclose(project([0.9, 0.3], d)[0], [0.6, 0.6])
    np.testing.assert_allclose(project([0.1, 0.6], d)[0], [0.1, 0.6])
    np.testing.assert_allclose(project([-2, 2], d)[0], [-0.5, 0.5])
    np.testing.assert_allclose(project([0.6], [[0]])[0], [0.6])


@pytest.mark.parametrize("n", [2, 3, 4])
def test_uniform_improvement(n):
    rng = np.random.default_rng(42)
    vocab = ["", "aaa", "a", "aab", "ba", "acd"]
    samples = list(product(vocab, repeat=n))
    raw = rng.normal(size=(len(samples), n))
    d = np.array([distances(x) for x in samples])
    y, gap = project(raw, d)
    assert gap.max() < 1e-12
    assert (changes(y) >= -d - 1e-12).all()
    np.testing.assert_allclose(project(y, d)[0], y, atol=2e-12)
    loss1 = ((raw - y) ** 2).sum(axis=1)
    for ref in vocab + ["abd", "eaacbbb"]:
        true = np.asarray([[f1(x, ref) for x in s] for s in samples], float)
        assert np.all(((raw - true) ** 2 - (y - true) ** 2).sum(axis=1) >= loss1 - 1e-12)


def test_irregular_shapes():
    rng = np.random.default_rng(903)
    vals = rng.normal(size=(2, 3, 4))
    d = np.zeros((2, 3, 4, 4))
    v, g = project(vals, d)
    np.testing.assert_allclose(v, np.repeat(vals.mean(axis=-1, keepdims=True), 4, axis=-1))
    assert g.shape == (2, 3)
    d[..., 0, 1] = 0.1
    with pytest.raises(ValueError):
        project(vals, d)
    with pytest.raises(ValueError):
        project(vals, [[0]])


def test_causes():
    x = np.array([[0.4, 0.51, 0.51], [0, 0, 0.01], [1, 1, 1]])
    assert list(choose(x)) == [2, 2, 2]
    assert list(choose(x, [0, 0, 1], 0.10)) == [2, 0, 1]
    with pytest.raises(ValueError):
        choose(x, [2, 0, 1], 0)
