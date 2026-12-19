import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def context(seed=677):
    from test_outside_data import toy

    from src.outside_field import Memory

    f, take, start, w = toy()
    b = f.pack(take, start, w)
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(len(f.d.token), 96)).astype("f2")
    h = rng.normal(size=(f.ptr[-1], 3)).astype("f2") * 3
    return f, take, b, Memory(mx.array(c), mx.array(h))


@pytest.mark.parametrize("kind", ["decay", "average"])
@pytest.mark.parametrize("seed", range(6))
def test_direct(kind, seed):
    from src.outside_field import direct, prepare

    _, _, b, mem = context(seed)
    z = prepare(b, mem, kind, mx.float32)
    y = direct(b, np.asarray(mem.code), np.asarray(mem.hint), average=kind == "average")
    np.testing.assert_allclose(y, np.asarray(z[4]), atol=2e-6, rtol=1e-5)
    assert np.max(abs(y[~b.visible])) == 0
    assert np.max(abs(y[0, :, 100:])) == 0
    assert np.max(abs(y[2, :, 100:200])) == 0
    assert np.max(abs(y[3, :, 200:300])) == 0
    for j in range(len(b.n)):
        v = y[j, b.visible[j], 100:].reshape(-1, 4, 100)
        if kind == "average":
            assert np.max(np.abs(np.diff(v, axis=0))) == 0
        else:
            np.testing.assert_allclose(v[1:, 0], v[:-1, 0] * np.exp(-1 / 8), atol=2e-13)
            np.testing.assert_allclose(v[1:, 3], v[:-1, 3] * np.exp(1 / 64), atol=2e-13)


def test_locality():
    from src.outside_field import Memory, channels, prepare

    _, _, b, mem = context()
    x = prepare(b, mem, "local", mx.float32)
    r = prepare(b, mem, "decay", mx.float32)
    y = prepare(b, mem, "plain", mx.float32)
    assert y[-1] is None
    np.testing.assert_array_equal(np.asarray(x[-1]), np.asarray(r[-1])[:, :, :100])
    np.testing.assert_array_equal(b.visible, np.asarray(x[2]))
    np.testing.assert_array_equal(
        np.asarray(x[3]).sum(1), 1 + b.size + (b.left > 0) + (b.left + b.size < b.n)
    )
    h = np.array(mem.hint)
    h[b.signal[1] : b.signal[1] + b.left[1], :] = 15
    a = prepare(b, Memory(mem.code, mx.array(h)), "decay", mx.float32)
    orig = np.asarray(r[-1])
    edit = np.asarray(a[-1])
    np.testing.assert_array_equal(orig[:, :, :100], edit[:, :, :100])
    np.testing.assert_array_equal(orig[:, :, 200:300], edit[:, :, 200:300])
    assert np.max(abs(orig[1, :, 100:200] - edit[1, :, 100:200])) > 0.1
    assert np.max(abs(orig[np.arange(5) != 1] - edit[np.arange(5) != 1])) == 0
    with pytest.raises(ValueError):
        channels("full")
    with pytest.raises(ValueError):
        Memory(mem.code[:, :4], mem.hint)


def test_sufficiency_and_kernel():
    rng = np.random.default_rng(1290)
    d = np.arange(1, 14)
    rates = np.array([1 / 8, 1 / 64])
    marks = rng.uniform(0.1, 1, size=(2, len(d)))
    a = marks * np.exp(-rates[:, None] * d)
    h = rng.normal(size=len(d))
    difference = np.linalg.svd(a, full_matrices=True)[2][3]
    assert np.linalg.norm(difference) > 0.99
    obs = np.exp(-np.linspace(0, 40, 4097)[:, None] * rates)
    np.testing.assert_allclose(obs @ a @ (h + difference), obs @ a @ h, atol=5e-14)
    recovered = np.linalg.solve(obs[[0, 1024]], (obs @ a @ h)[[0, 1024]])
    np.testing.assert_allclose(recovered, a @ h, atol=1e-12)
