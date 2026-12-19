import mlx.core as mx
import numpy as np

from src.linden_net import CHANNELS, NARROW, PREFIX, D, rate, residual


def test_gate_vjp_and_null():
    device = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        rng = np.random.default_rng(42)
        h = rng.normal(size=(1, 3, D)).astype("f")
        z = rng.normal(size=(1, 3, 3 * CHANNELS + 2)).astype("f")
        z[:, :, -2:] = np.abs(z[:, :, -2:])
        z[:, 1] = 0
        x = mx.array(h)
        m = mx.array(z)
        state = {
            PREFIX + "first." + k: mx.array((rng.normal(size=s) * 0.04).astype("f"))
            for k, s in (
                ("codes", (3 * CHANNELS + 2, NARROW)),
                ("gate", (D, NARROW)),
                ("out", (NARROW, D)),
            )
        }
        y = np.asarray(residual(state, x, m, "first"))
        assert y.shape == h.shape and np.all(y[:, 1] == 0) and np.any(y != 0)
        v = mx.array(rng.normal(size=h.shape).astype("f"))

        def objective(q):
            return mx.sum(v * residual(state, q, m, "first"))

        g = mx.grad(objective)(x)
        d = mx.array(rng.normal(size=h.shape).astype("f"))
        delta = 0.002
        numeric = ((objective(x + delta * d) - objective(x - delta * d)) / (2 * delta)).item()
        reference = mx.sum(g * d).item()
        np.testing.assert_allclose(numeric, reference, atol=0.002, rtol=0.002)
    finally:
        mx.set_default_device(device)


def test_rate_and_warmup():
    q = [rate(k, 1000) for k in range(1000)]
    assert np.argmax(q) == 95
    assert q[-1] == 0.125 and q[0] == 1 / 96
