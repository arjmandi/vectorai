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
    from src.folio_cache import Bank

    rng = np.random.default_rng(108)
    q = mx.array(rng.normal(size=(4, 72, 16)), dtype=mx.float32)
    k = mx.array(rng.normal(size=(4, 83, 16)), dtype=mx.float32)
    v = mx.array(rng.normal(size=(4, 83, 16)), dtype=mx.float32)
    return q, Bank(83, k, v)


@pytest.mark.parametrize("m,n", [(50, 10), (10, 50), (20, 20), (310, 22)])
def test_solver(m, n):
    from src.match_fit import least_squares

    rng = np.random.default_rng(m)
    a = rng.normal(size=(m, n)).astype("f")
    y = rng.normal(size=(m, 6)).astype("f")
    c, flag = least_squares(a, y)
    assert flag == 0
    direct = np.linalg.lstsq(a.astype("d"), y.astype("d"), rcond=None)[0]
    np.testing.assert_allclose(c, direct, atol=2e-5, rtol=3e-5)
    zero, flag = least_squares(np.zeros_like(a), y)
    assert flag and np.max(np.abs(zero)) == 0


def test_fully_retained():
    from src.match_fit import reference

    rng = np.random.default_rng(124)
    m = rng.uniform(size=(48, 14)).astype("f")
    p = m / m.sum(1, keepdims=True)
    v = rng.normal(size=(14, 16)).astype("f")
    w, y, fail = reference(p, p @ v, p.max(1, keepdims=True), 888)
    assert not fail
    np.testing.assert_allclose(w, 1.0, atol=5e-6)
    np.testing.assert_allclose(v, y, atol=2e-5)


def test_reference_numerics():
    from src.match_fit import reference

    rng = np.random.default_rng(955)
    x = rng.normal(size=(345, 100))
    x[:, 1] -= 5
    k = x[:, :16]
    p = np.exp(x)
    p /= p.sum(1, keepdims=True)
    y = p @ rng.normal(size=(100, 32))
    w, z, fail = reference(
        p[:, :16].astype("f"), y.astype("f"), p.max(1, keepdims=True).astype("f"), 778
    )
    assert not fail
    a = np.exp(k - x.max(1, keepdims=True))
    b = np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)
    bounds = np.exp([-3, 3])
    c = np.clip(np.linalg.lstsq(a, b, rcond=None)[0], *bounds)
    u = np.random.default_rng(778).standard_normal((16, 1))
    for _ in range(3):
        u = (a.T @ a) @ u
        u /= np.linalg.norm(u)
    eta = 1 / np.linalg.norm(a @ u) ** 2
    for _ in range(2):
        c = np.clip(c - eta * (a.T @ (a @ c - b)), *bounds)
    np.testing.assert_allclose(c, w, atol=1.5e-4)
    h = a * c.T
    h /= h.sum(1, keepdims=True)
    np.testing.assert_allclose(h @ z, h @ np.linalg.lstsq(h, y, rcond=None)[0], atol=1.5e-5)


@pytest.mark.parametrize("step", [0, 0.5])
def test_scores(step):
    from src.match_fit import choose, observe, scores
    from src.orbit_law import rate

    q, b = arrays()
    k, v = b.interior()
    x = np.array(q).astype(float) @ np.array(k).swapaxes(1, 2) / 4
    p = np.exp(x)
    p /= p.sum(-1, keepdims=True)
    g = rate(np.asarray(q)) @ np.array(k).swapaxes(1, 2) / 4
    d = p * (g - (g * p).sum(-1, keepdims=True))
    r = scores(q, k, limit=11, step=step)
    actual = (p * p + step**2 * d * d).mean(1)
    np.testing.assert_allclose(np.asarray(r), actual, atol=1e-8)
    j, s = choose(r, 20)
    np.testing.assert_allclose(s, -np.sort(-actual, axis=1)[:, :20], atol=1e-8)
    peak, rows = observe(q, k, v, j, True, limit=5)
    np.testing.assert_allclose(np.asarray(peak), p.max(-1, keepdims=True), atol=2e-6)
    np.testing.assert_allclose(np.asarray(rows.dy), d @ np.asarray(v), atol=2e-6)
    np.testing.assert_allclose(
        np.asarray(rows.p), np.take_along_axis(p, np.asarray(j)[:, None], 2), atol=2e-6
    )


@pytest.mark.parametrize("method", ["reference", "raw", "relative", "slope"])
def test_budgets(method):
    from src.folio_cache import Bank
    from src.match_fit import choose, fit_heads, scores

    q, b = arrays()
    q = q.astype(mx.bfloat16)
    b = Bank(b.offset, b.key.astype(q.dtype), b.value.astype(q.dtype))
    k, _ = b.interior()
    j, _ = choose(scores(q, k, limit=9), 40)
    sizes = [12, 33, 12, 22]
    out, flag = fit_heads(b, q, j, sizes, method, 646, limit=12)
    assert flag == 0
    for i, (h, n) in enumerate(zip(out, sizes, strict=True)):
        assert h.key.shape == (n + 24, 16)
        assert mx.array_equal(h.value[:16], b.value[i, :16]).item()
        assert mx.array_equal(h.key[-8:], b.key[i, -8:]).item()
        assert mx.array_equal(h.key[16:-8], mx.take(k[i], j[i, :n], axis=0)).item()
        assert mx.isfinite(h.value).all().item()
        if method == "reference":
            assert mx.abs(h.weight).max().item() <= 3.00001
