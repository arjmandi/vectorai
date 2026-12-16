import numpy as np
import pytest

from src.role_features import H, M, N, D, Reader, focus, summarize, combine
from src.native import extension


def ids(n):
    return np.array([101, 1] + [45] * n + [102] + [103] * (29 - n), dtype="<u2")


@pytest.mark.parametrize("n", range(30))
def test_visible(n):
    keep, basis = focus(ids(n))
    if n == 0:
        assert tuple(keep) == (1,)
    else:
        np.testing.assert_array_equal(keep, np.arange(2, 2 + n))
    assert basis.shape == (4, max(n, 1))
    np.testing.assert_allclose(basis.sum(1), 1.0, atol=2e-7)
    np.testing.assert_array_equal(basis, basis[::-1, ::-1])


def test_mask():
    z = ids(14)
    z[5] = 102
    z[4] = 103
    assert len(focus(z)[0]) == 14
    z[-1] = 0
    with pytest.raises(ValueError):
        focus(z)


def test_native_matches_numpy():
    rng = np.random.default_rng(26)
    p = np.r_[0, np.cumsum(rng.integers(3, 301, M))].astype("i")
    x = rng.uniform(-1, 1, (N, p[-1])).astype("f")
    x[:3, :] = 1.0
    op = extension("role")
    raw = op.measure(x, p)
    for i, (l, r) in enumerate(zip(p[:-1], p[1:], strict=True)):
        block = x[:, l:r].astype(float)
        a = np.sort(block, axis=1)
        vals = np.stack(
            [
                a[:, -1],
                a[:, -1] - a[:, -2],
                block.mean(1),
                block.std(1),
                np.argmax(block, axis=1) / (r - l - 1),
            ]
        )
        np.testing.assert_allclose(raw[:, :, i], vals, atol=2e-7)
    for n in (0, 1, 7, 29):
        f = summarize(ids(n), raw)
        assert f.role.shape == (M, H)
        np.testing.assert_allclose(f.mean[:, 0], raw[0].mean(0, dtype=float), rtol=1.0e-7)
        assert f.layer("mean").shape == (M, 1)
        assert f.layer("local").shape[1] < f.layer("relative").shape[1]
        z = combine(np.zeros((M, 90), "f"), f.layer("relative"))
        assert z.shape[1] == 90 + f.layer("relative").shape[1]
    with pytest.raises(ValueError):
        op.measure(x, p[1:])
    x[0, 13] = np.nan
    with pytest.raises(ValueError):
        op.measure(x, p)


def test_competition_changes_relative_only():
    rng = np.random.default_rng(41)
    x = rng.uniform(0, 1, (5, N, M)).astype("f")
    y = x.copy()
    y[0, :, 1:] *= 0.2
    a, b = [summarize(ids(25), v) for v in (x, y)]
    for key in ("mean", "local"):
        np.testing.assert_array_equal(a.layer(key)[0], b.layer(key)[0])
    assert not np.array_equal(a.role[0], b.role[0])
    assert np.max(np.abs(a.relative[0] - b.relative[0])) > 1.0


def test_reader():
    rng = np.random.default_rng(513)
    p = np.r_[0, np.cumsum(rng.integers(3, 12, size=M))]
    x = rng.normal(size=(p[-1], D)).astype("f") * 0.07
    q = rng.normal(size=(N, D)).astype("f") * 0.07
    order = rng.permutation(M)
    reader = Reader(x, p)
    f = reader.probe(order, q, ids(5))
    v = reader.book.full(q, 128)
    np.testing.assert_allclose(f.mean[:, 0], v[order], rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        reader.probe(order * 0, q, ids(5))
