import numpy as np
import pytest
from bounds import ambiguity, tail
from budget import Panel, encode_network
from coupled import mix_np, solve, unwrap, wrap
from record import grid, restore
from scipy.linalg import hadamard


@pytest.mark.parametrize("n", (12, 25, 48, 127))
def test_dense_map(n):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, n, 6))
    m = 1 << (n - 1).bit_length()
    d = np.diag((-1.0) ** np.arange(n))
    h = hadamard(m)[:n, :n] / np.sqrt(m)
    k = (d @ h - h @ d) / 2
    assert np.linalg.norm(k, ord=2) <= 1 + 1e-10
    assert np.allclose(k.T, -k)
    assert np.all(np.count_nonzero(k, axis=1) >= n // 2)
    np.testing.assert_allclose(mix_np(x), k @ x, atol=1e-12)


def test_controlled_rates():
    assert 0.12 < ambiguity()["hamming_error_floor"] < 0.121
    assert tail(5, 16) < 2.37e-8


@pytest.mark.parametrize("g", (1, 12))
def test_graph_roundtrip(g):
    mx = pytest.importorskip("mlx.core")
    from coupled_fit import forward
    from network import initialize, python_params, qat

    x = grid(40, 6) if g == 1 else np.random.default_rng(32).normal(size=(9, 12, 6))
    p = Panel("toy", x, x, x, x, g, x.shape[1])
    s = p.spec("flow", 4, 10)
    params = initialize(s, p, 1254)
    raw = encode_network(s, python_params(params), 4096)
    q = None if g == 1 else x
    for mode in ("independent", "global"):
        w = wrap(raw, mode)
        assert len(w) == len(raw) and unwrap(w) == (mode, raw)
        expected = solve(w, q)
        train = np.array(forward(qat(params, s), mx.array(x, mx.float32), s, mode))
        np.testing.assert_allclose(train, expected, rtol=3e-5, atol=1e-5)
        reference = solve(w, q, reference=True)
        np.testing.assert_allclose(expected, reference, atol=5e-5)
        if mode == "independent":
            np.testing.assert_allclose(expected, restore(raw, q, mode="no_space"), atol=1e-12)
        damaged = bytearray(w)
        damaged[40] ^= 3
        with pytest.raises(ValueError):
            unwrap(bytes(damaged))
