import numpy as np
import pytest

from src.paper_meaning import changes, compare, cross


def test_adverse_ties_and_restricted_foils():
    k = np.array(
        [[0.9, 0.9, 0.7, 0.95], [0.6, 0.7, 0.8, 0.9], [0.7, 0.3, 0.8, 0.9], [0.2, 0.1, 0.8, 0.9]]
    )[:, None, None, :]
    label = np.array([0, 0, 1, 1])
    d = compare(k, label)
    assert np.array_equal(d["unique"].ravel(), [0, 0, 0, 1])
    assert np.allclose(d["rr"].ravel(), [1 / 3, 1 / 3, 0.5, 1.0])
    assert np.allclose(d["margin"].ravel(), [-0.05, -0.2, -0.1, 0.1])
    assert np.array_equal(d["within_unique"].ravel(), [0, 1, 0, 1])
    assert np.allclose(d["within_rr"].ravel(), [0.5, 1, 0.5, 1])
    assert all(c == 0 for _, _, c in changes(k, k, label))
    with pytest.raises(ValueError):
        compare(k, np.arange(4))


def test_cross_reference_orders():
    r = np.random.default_rng(42).standard_normal((12, 3, 8))
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    y = np.stack([r, r[::-1]], axis=1)
    s = cross(r, y)
    assert np.array_equal(np.argmax(s[:, 0], axis=2), np.tile(np.arange(len(r))[:, None], (1, 3)))
    assert np.array_equal(s[:, 1], s[::-1, 0])
    with pytest.raises(ValueError):
        cross(2 * r, y)
