import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def arrays():
    rng = np.random.default_rng(108)
    q = rng.normal(size=(3, 92, 24))
    k = rng.normal(size=(3, 55, 24))
    v = rng.normal(size=k.shape)
    beta = rng.normal(size=k.shape[:2])
    j = np.stack([rng.choice(55, 13, replace=False) for _ in range(3)])
    return tuple(mx.array(t, dtype=mx.float32) for t in (q, k, v, beta)) + (mx.array(j),)


def np32(x):
    return np.asarray(x.astype(mx.float32))


@pytest.mark.parametrize("scale", [0.0, 0.125, 0.5, 0.9])
def test_moments(scale):
    from src.orbit_fit import moments
    from src.orbit_law import system

    q, k, v, b, j = arrays()
    a, r = moments(q, k, b, scale, v[:, :10])
    joined = np.concatenate([np32(k), np32(v[:, :10])], axis=1)
    masses = np.concatenate([np32(b), np.zeros((3, 10))], axis=1)
    x, y = system(np32(q), joined, masses, scale)
    np.testing.assert_allclose(x, a, atol=2e-6)
    np.testing.assert_allclose(y, r, atol=2e-6)


@pytest.mark.parametrize("method", ["response", "slope", "pair"])
def test_rows(method):
    from src.folio_fit import Fit
    from src.orbit_fit import samples
    from src.orbit_law import rotate

    q, k, v, _, j = arrays()
    h = 0.5
    rows = samples(q, k, v, j, Fit(method, step=h), 13)

    def truth(dt):
        t = rotate(np32(q), dt) @ np32(k).swapaxes(1, 2) / np.sqrt(k.shape[2])
        w = np.exp(t)
        w /= w.sum(-1, keepdims=True)
        return np.take_along_axis(w, np.asarray(j)[:, None], axis=2), w @ np32(v)

    if method == "pair":
        pred = [np.concatenate(t, axis=1) for t in zip(truth(-h), truth(h), strict=True)]
    else:
        pred = list(truth(0.0))
        if method == "slope":
            eps = 2e-5
            pred.extend((a - b) / (2 * eps) for a, b in zip(truth(eps), truth(-eps), strict=True))
    for t, u in zip(pred, rows.arrays(), strict=True):
        np.testing.assert_allclose(t, np32(u), atol=2e-6)


@pytest.mark.parametrize("method", ["fold", "query", "paired", "drop"])
@pytest.mark.parametrize("step", [0, 0.5])
def test_maskless(method, step):
    from src.folio_cache import Bank
    from src.orbit_fit import project
    from src.orbit_law import Family, system

    q, k, v, b, j = arrays()
    bank = Bank(60, k, v, b)
    new, correction, cost = project(q, bank, None, method, step)
    assert new.bias is None and new.offset == bank.offset
    assert (correction is None) == (method in ("fold", "drop"))
    if method == "drop":
        assert new.key is k and cost is None
        return
    f = Family.from_moments(*system(np32(q), np32(k), np32(b), step))
    d = f.ordinary()
    if method == "query":
        d = f.compensate(d)
    if method == "paired":
        d = f.paired()[0]
    h = d.project(method != "paired")
    np.testing.assert_allclose(cost, f.cost(d), rtol=5e-5)
    tail = v[:, :8]
    qr = q.reshape(12, 23, -1)
    cold = correction.queries(qr) if correction is not None else qr
    end = correction.keys(tail) if correction is not None else tail
    treated = mx.concatenate([new.key, end], axis=1)
    predicted = np32(cold).reshape(q.shape) @ np32(treated).swapaxes(1, 2)
    truth = h.queries(np32(q)) @ np.concatenate(
        [h.keys(np32(k), np32(b)), h.keys(np32(tail))], axis=1
    ).swapaxes(1, 2)
    np.testing.assert_allclose(truth, predicted, atol=0.003, rtol=5e-5)
    if correction:
        assert correction.size == 3 * (2 * 24 + 2) * 4
        if method == "query":
            assert correction.keys(tail) is tail


@pytest.mark.parametrize("offset", [0, 110, 7155, 8191])
def test_rope(offset):
    from mlx.nn import RoPE

    from src.orbit_fit import angular, rotate, transport
    from src.orbit_law import rate

    raw = mx.array(np.random.default_rng(offset).normal(size=(8, 34, 128)), dtype=mx.float32)
    pos = np.arange(offset, offset + raw.shape[1])
    stock = RoPE(128, traditional=False, base=5_000_000)(raw[None], offset=offset)[0]
    now = rotate(raw, pos)
    np.testing.assert_allclose(np32(stock), np32(now), atol=0.004)
    np.testing.assert_allclose(np32(angular(now)), rate(np32(now)), atol=1e-6)
    base = transport(raw, 2, 9000, pos)
    np.testing.assert_allclose(np32(base), np32(now).reshape(2, 136, 128))


def test_positions():
    from src.orbit_fit import forecast, transport

    p = forecast(384, 7999)
    assert sorted(p.tolist()) == sorted(list(range(7999, 8127)) * 3)
    with pytest.raises(ValueError):
        forecast(3, 88, 53)
    with pytest.raises(ValueError):
        transport(mx.zeros((5, 4, 8)), 2, 88)
