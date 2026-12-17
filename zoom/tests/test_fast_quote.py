import numpy as np
import pytest

from src.feather import dense
from src.quote_certificate import LENGTHS, diagnostic, parallel


def test_parallel_elimination():
    values = list(diagnostic({"parallel": parallel}))
    assert tuple(x["length"] for x in values) == LENGTHS
    assert max(x["constant"] for x in values) < 1e-5
    assert max(x["error"] for x in values) < 1e-5


@pytest.mark.parametrize("size", [1, 2, 4, 19, 30, 31, 32, 33, 81])
def test_solve_vs_dense(size):
    rng = np.random.default_rng(78)
    v = (2, size, 4)
    m = rng.uniform(0.1, 10, v).astype("f")
    edge = rng.uniform(0, 512, v).astype("f")
    edge[:, -1] = 0
    u = rng.normal(size=(*v, 12)).astype("f")
    ref = dense(m.astype(float), edge.astype(float), u.astype(float))
    z = parallel(m, edge, u)
    np.testing.assert_allclose(z, ref, rtol=0, atol=2e-6)


def test_one_exchange_factored():
    mx = pytest.importorskip("mlx.core")
    from src.fast_quote import transfer
    from src.feather import solve

    rng = np.random.default_rng(87)
    b, d, q, g, k = 7, 37, 11, 4, 12
    m, n = (rng.uniform(0.1, 1, (b, length, g)).astype("f") for length in (d, q))
    u, v = (rng.normal(size=(*x.shape, k)).astype("f") for x in (m, n))
    c = rng.uniform(0, 512, m.shape).astype("f")
    c[:, -1] = 0
    a = rng.uniform(0, 1, (b, d, q)).astype("f")
    e = rng.uniform(0, 8, (b, d, g)).astype("f")
    h = e[..., None] * a[:, :, None, :]
    ss = (n[..., None] * v + np.einsum("bdgq,bdgk->bqgk", h, u)) / (
        n + h.sum(1).transpose(0, 2, 1)
    )[..., None]
    mass = m + h.sum(3)
    rhs = (m[..., None] * u + np.einsum("bdgq,bqgk->bdgk", h, ss)) / mass[..., None]
    expected = solve(mass, c, rhs)
    before = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        result = transfer(*(mx.array(x) for x in (m, c, u, n, v, a, e)), "host")
        np.testing.assert_allclose(np.asarray(result), expected, rtol=0, atol=1e-6)
    finally:
        mx.set_default_device(before)
