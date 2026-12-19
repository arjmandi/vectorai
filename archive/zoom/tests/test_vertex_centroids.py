import numpy as np
import pytest

from src.vertex_atlas import Atlas, V
from src.vertex_centroids import Quantizer, closest, train
from src.vertex_controls import HEAD, decode, full_packet
from src.vertex_data import D


def test_order():
    x = np.array([[0, 1], [0, 2], [0, 3]], "f")
    c = np.array([[0, 0], [0, 1], [0, 3], [0, -1]], "f")
    np.testing.assert_array_equal(closest(x, c, 2), [[1, 0], [1, 2], [2, 1]])
    with pytest.raises(ValueError):
        train([0, 24])


def test_hierarchy_and_residual():
    rng = np.random.default_rng(108)
    # Probe every subtree. In this limit the result must be exhaustive.
    c = rng.normal(0, 0.1, (5, D)).astype("f")
    t = rng.normal(0, 0.1, (5, 7, D)).astype("f")
    tree = Quantizer.read(Quantizer(c, t, 5).export())
    a = rng.normal(0, 0.1, D).astype("f")
    e = a / np.linalg.norm(a)
    bg = Atlas(
        np.zeros((V, D)), a, np.zeros_like(e), e, e, np.ones(D), np.ones(D), np.eye(D), np.eye(D)
    )
    atlas = tree.bind(bg)
    p = np.array([0, 5, 21, 24, 79, 328, 625])
    x = rng.normal(0, 0.04, (p[-1], D)).astype("f")
    z = tree.small.reshape(-1, D)
    ids = rng.integers(0, len(z), len(x))
    x += a + z[ids]
    x[p[:-1]] = x[p[1:] - 1] = a
    w, err = tree.assign(x - a)
    direct = ((x[:, None] - a - z) ** 2).sum(axis=2)
    np.testing.assert_array_equal(w, direct.argmin(1))
    np.testing.assert_allclose(err, direct.min(1), rtol=3e-7)
    d, dist = tree.convert(x, p)
    assert d.rate.sum() == len(x) - 3 * (len(p) - 1)
    assert np.isfinite(dist)
    raw = full_packet(x, p, atlas, tree, bytes(32))
    assert len(raw) == HEAD.size + 32 + 2 * (len(p) - 1) + 28 * len(x)
    recovered, borders = decode(raw, atlas, bytes(32))
    np.testing.assert_array_equal(borders, p)
    assert np.linalg.norm(x - recovered) < np.linalg.norm(x - a - z[w]) * 0.4
    with pytest.raises(ValueError):
        decode(raw, bg, bytes(32))
    with pytest.raises(ValueError):
        full_packet(x, p, bg, tree, bytes(32))
