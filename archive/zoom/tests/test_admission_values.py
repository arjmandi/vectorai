"""Check intervention statistics, discrete support and exact clipping."""

import numpy as np
import pytest
from scipy.special import expit

from src.admission_values import Book, intervene, replace_every, revealed
from src.conditional import Imputer


def literal(x, t):
    b = x.shape[-1]
    result = np.empty((*x.shape, 6), "f")
    for j in range(b):
        y = x.astype("d", copy=True)
        y[..., j] = t
        z = (y - y.mean(2, keepdims=True)) / np.maximum(1.0e-6, y.std(2, keepdims=True))
        result[..., j, 0] = t
        result[..., j, 1] = t - y.max(2)
        result[..., j, 2] = z[..., j]
        result[..., j, 3] = np.argsort(
            np.argsort(-y, axis=2, kind="stable"), axis=2, kind="stable"
        )[..., j]
        result[..., j, 4] = y.mean(2)
        result[..., j, 5] = z.max(2)
    return result


@pytest.mark.parametrize("m", [1, 2, 3, 7, 32])
@pytest.mark.parametrize("seed", range(12))
def test_intervention(seed, m):
    rng = np.random.default_rng(seed)
    x = rng.choice([1.0, 2.0, 3.0, 5.0, 8.0], size=(4, 9, m)) if seed % 2 else rng.random((4, 9, m))
    x[1, 2] = 3.0
    x[2, 1] = 3.0
    x[2, 1, 0] = 2.0
    for t in (0.0, 2.0, 3.0, 5.0, 20.0):
        np.testing.assert_allclose(replace_every(x, t), literal(x, t), atol=2.0e-6, rtol=1.0e-6)


def test_laws():
    class Toy:
        n, width = 2, 4

        def respond(self, u):
            return u[:, :, 0] - 0.21 * u[:, :, 3]

    scores = np.array([-2.0, -1.0, 0.0, 1.0])
    mass = np.ones((2, 4, 4)) * 0.25
    im = Imputer(mass, scores)
    y = intervene(Toy(), im)
    direct = np.stack(
        [
            expit(
                literal(next(im.draws("16")), t)[..., 0]
                - 0.21 * literal(next(im.draws("16")), t)[..., 3]
            ).mean(0)
            for t in scores
        ],
        axis=2,
    )
    np.testing.assert_allclose(y, direct, atol=1.0e-6)
    b = Book.from_table(dict(teacher16=y, tail=np.full((2, 3), 0.2), probability=mass), "teacher16")
    c = np.ones((2, 7), "i")
    for radius in (0, 0.125, 1.0, np.inf):
        v, g, lo, h = b.priorities(c, radius, 0.75)
        assert np.all(lo <= g) and np.all(g <= h)
        assert np.all(lo[:, 4:] == h[:, 4:])
        if not radius:
            np.testing.assert_array_equal(lo, h)
        for k in range(4):
            r = revealed(v, g, np.full((2, 4), k))
            assert np.all(lo <= r) and np.all(r <= h)
    with pytest.raises(ValueError):
        b.priorities(c, -1, 1.0)
    with pytest.raises(ValueError):
        revealed(v, g, np.array([[-1] * 4] * 2))
