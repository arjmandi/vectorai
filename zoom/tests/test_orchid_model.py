import numpy as np
import pytest

from src.orchid_model import ORDER, extend, level_values, preference, stack


def probe(salt="abc"):
    rng = np.random.default_rng(42)
    a = np.full(6, 5)
    x = rng.integers(0, 6, (52, 6))
    f = rng.uniform(size=(52, 3, 4, 12))
    z = rng.uniform(size=(3, 6))
    return level_values((14, 17, 21), f, x, a, z, salt)


def test_fraction():
    c = np.array([[0, 0], [3, 2], [4, 2], [0, 2]])
    n = np.array([4, 2])
    z = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    u, g = preference(c, n, z)
    assert np.isfinite(u).all()
    assert np.all(u[0, :7] == 0) and u[1, 2] == 1
    assert np.allclose(g[0][:, 3], [0, 0.875, 1, 0.5])
    assert np.allclose(g[0][1, 4], 0.5)
    assert np.allclose(g[1][:, 0], [0, 0.75, 1, 0])
    assert np.allclose(g[2][:, 0], [0, 1, 1, 1])
    with pytest.raises(ValueError):
        preference(c + 1, n, z)


def test_numbers_and_ablations():
    rows = [probe(), probe("123")]
    extra = stack(rows)
    p = extra[-1]
    assert np.array_equal(p, stack([probe(), probe("123")])[-1])
    assert not np.array_equal(p, np.arange(len(p)))
    group = np.repeat(np.arange(6), [14, 14, 17, 17, 21, 21])
    assert np.array_equal(group[p], group)
    base = np.arange(104, dtype="f")[:, None]
    z = {k: extend(base, extra, k) for k in ORDER}
    for a, b in zip(ORDER[:-2], ORDER[1:-1], strict=True):
        assert np.array_equal(z[a], z[b][:, : z[a].shape[1]])
    i = z["attention"].shape[1]
    assert np.array_equal(z["shuffled"][:, :i], z["attention"])
    assert np.array_equal(z["shuffled"][:, i:], z["finite"][p, i:])
    assert z["tangent"].shape[1] - i == 160
    assert np.isfinite(z["finite"]).all()


def test_no_cross_level_scaling():
    rng = np.random.default_rng(92)
    c = np.ones((20, 4))
    n = np.full(4, 4)
    z = np.zeros((3, 4))
    field = rng.normal(size=(20, 3, 4, 12))
    q = level_values((5, 7, 8), field, c, n, z, "x")
    field[5:] += 1.0
    again = level_values((5, 7, 8), field, c, n, z, "x")
    assert all(np.array_equal(a, b) for a, b in zip(q[0], again[0], strict=True))
    assert not np.array_equal(q[2][1], again[2][1])
    f = np.zeros((3, 3, 4, 12))
    single = level_values((1, 1, 1), f, c[:3], n, z, "y")
    for s in single:
        for x in s[:-1]:
            assert np.isfinite(x).all()
