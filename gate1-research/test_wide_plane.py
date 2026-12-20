import numpy as np
import pytest
from contrast_planes import split
from wide_plane import path, separator, wide


def test_closest_segments():
    p = np.asarray([[0.0, 0.0], [2.0, 0.0]])
    q = np.asarray([[0.2, 1.0], [0.2, 2.0]])
    np.testing.assert_allclose(separator(p, q)[2], 0.5)
    np.testing.assert_allclose(separator(p, p + [3.0, 0])[2], 0.5)
    np.testing.assert_allclose(separator(p, p + [0.0, 2])[2], 1.0)
    assert separator(p, p + [1.0, 0.0]) is None
    p = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    q = np.asarray([[0.4, -2.0, 3.0], [0.4, 1.0, 3.0]])
    np.testing.assert_allclose(separator(p, q)[2], 1.5)


@pytest.mark.parametrize("d", [1, 2, 12, 768])
def test_maximum(d):
    rng = np.random.default_rng(202 + d)
    for _ in range(10):
        x = rng.normal(size=(4, d))
        n, b, r, m = wide(x)
        assert r >= split(x)[2] - 1e-8
        assert np.isclose(np.linalg.norm(n), 1)
        assert min(abs(x @ n - b)) >= r - 1e-8 and sum(m) == 2
        # Compare with a dense random family of balanced planes.
        directions = rng.normal(size=(d, 256))
        directions /= np.linalg.norm(directions, axis=0)
        s = np.sort(x @ directions, axis=0)
        assert max(s[2] - s[1]) <= 2 * r + 1e-8
        for j, t in enumerate(x):
            k, bits, h = path(x, target=t)
            assert k == j and path(x, signs=bits)[0] == j
            assert path(x, target=t + 0.9 * min(h) * n)[0] == j


def test_errors():
    for x in (np.zeros((4, 2)), np.ones((3, 1)), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            wide(x)
    with pytest.raises(ValueError):
        path(np.eye(4), signs=[0])
