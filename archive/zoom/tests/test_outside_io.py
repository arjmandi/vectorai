import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def test_law():
    from test_outside_field import context

    from src.outside_io import COLS, law, summarize

    f, take, b, _ = context()
    rng = np.random.default_rng(1857)
    z = rng.normal(size=(len(take), b.ids.shape[1] + 2, 2)).astype("f")
    p, logz = law(z, b)
    y = summarize(z, b)
    assert y.shape == (len(take), len(COLS))
    for k in range(len(take)):
        visible = np.flatnonzero(b.visible[k])
        cols = [0, *visible]
        if b.left[k] > 0:
            cols.append(z.shape[1] - 2)
        if b.left[k] + b.size[k] < b.n[k]:
            cols.append(z.shape[1] - 1)
        w = np.exp(z[k, cols].astype("d"))
        np.testing.assert_allclose(logz[k], np.log(w.sum(0)), atol=5e-7)
        np.testing.assert_allclose(p[k, cols], w / w.sum(0), rtol=1e-6)
        np.testing.assert_allclose(p[k].sum(0), 1, atol=5e-7)
        assert np.all(np.delete(p[k], cols, axis=0) == 0)
        candidates = sorted(
            [(z[k, i, 0] + z[k, j, 1], i, j) for i in visible for j in visible if 0 <= j - i < 30],
            reverse=True,
        )
        a, beg, end = candidates[0]
        np.testing.assert_array_equal(
            y[k, :2], [beg - b.offset[k] + b.left[k], end + 1 - b.offset[k] + b.left[k]]
        )
        np.testing.assert_allclose(y[k, 2:5], [a, z[k, 0].sum(), a - candidates[1][0]], atol=1e-6)
    with pytest.raises(ValueError):
        law(z[:, :-2], b)


def test_snapshot(tmp_path, monkeypatch):
    from test_outside_model import fake

    from src import outside_io as io
    from src.outside_model import storage

    monkeypatch.setattr(io, "HOME", tmp_path)
    w, *_ = fake("decay")
    assert len(io.save("decay", 1, w)) == 64
    read = io.load("decay", 1, w)
    for k, v in storage(w, mx.float16).items():
        np.testing.assert_array_equal(np.asarray(read[k]), np.asarray(v))
    with pytest.raises(ValueError):
        io.load("decay", 1, {})
    with pytest.raises(ValueError):
        io.checkpoint("bad", 2)
    io.checkpoint("decay", 1).replace(io.checkpoint("average", 2))
    with pytest.raises(ValueError):
        io.load("average", 2)


def test_quotations():
    from test_outside_field import context

    from src.outside_io import char_positions
    from src.outside_set import Study

    f, take, _, mem = context()
    study = Study(f, mem, None, None, None)
    slots = np.column_stack([np.arange(len(f.d.token)) * 2, np.arange(len(f.d.token)) * 2 + 1])
    z = np.zeros((len(take), 2, 3))
    z[:, :, 1] = [1, 2]
    a, b = char_positions(study, take, z, slots)
    expected = 2 * f.d.ptr[f.j[take]]
    np.testing.assert_array_equal(a, np.tile(expected[:, None], (1, 2)))
    np.testing.assert_array_equal(b, a + [1, 3])
    z[:, 1, 0] = 2
    with pytest.raises(ValueError):
        char_positions(study, take, z, slots)
