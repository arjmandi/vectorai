import numpy as np
import pytest
import record
from budget import Panel, caps, encode_network, largest, neural_size
from record import Payload, Spec, flow_field, integrate, pack, quantize, restore, seal, unpack
from scipy.integrate import solve_ivp


def panel(groups=1):
    g = np.random.default_rng(180)
    n = 48 if groups == 1 else 12
    x = record.grid(n, 6) if groups == 1 else g.normal(size=(8, n, 6))
    y = g.normal(size=x.shape)
    return Panel("task-9-train" if groups == 1 else "novel-24", x, y, x, y, groups, n)


@pytest.mark.parametrize("bits", range(1, 17))
@pytest.mark.parametrize("n", (1, 16, 37, 512))
def test_codes(bits, n):
    x = np.random.default_rng(n).integers(1 << bits, size=n)
    data = pack(x, bits)
    assert len(data) == (n * bits + 7) // 8
    np.testing.assert_array_equal(unpack(data, n, bits), x)


def test_dirty_padding_overflow_and_header():
    for bad in ([16], [-1]):
        with pytest.raises(ValueError):
            pack(bad, 4)
    with pytest.raises(ValueError):
        unpack(b"\xff", 1, 3)
    s = Spec("flow", 8, 1, 2, 2, 2, 20)
    a = np.eye(2)[None]
    data, _ = quantize(a, 8)
    raw = seal(s, [data, data, record.half([0, 0])], 80)
    assert record.HEADER.size == 32
    assert Payload(raw).used == 52
    for pos in (0, 5, 14, 26, 34, 79):
        x = bytearray(raw)
        x[pos] ^= 1
        with pytest.raises(ValueError):
            Payload(x)
    with pytest.raises(ValueError):
        seal(s, [data, data], 35)
    with pytest.raises(ValueError):
        restore(raw, np.ones((1, 20, 2)))
    with pytest.raises(ValueError):
        restore(raw, dictionary=np.ones((20, 2)))


def test_skew_and_interaction():
    rng = np.random.default_rng(16)
    a = rng.normal(size=(1, 6, 6))
    h = np.full((1, 9, 6), 100.0)
    drive = rng.normal(size=h.shape)

    def derivative(i, j):
        e = np.zeros_like(h)
        e.ravel()[j] = 1e-4
        return (flow_field(h + e, a, drive) - flow_field(h - e, a, drive)).ravel()[i] / 2e-4

    np.testing.assert_allclose([derivative(1, 0), derivative(0, 1)], [0.17, -0.17], atol=1e-8)
    np.testing.assert_allclose([derivative(6, 0), derivative(0, 6)], [0.09, -0.09], atol=1e-8)
    e = np.zeros_like(h)
    e[:, 0, :] = 0.1
    assert np.linalg.norm((integrate(a, drive + e) - integrate(a, drive))[:, 1]) > 1e-6


@pytest.mark.parametrize("groups", (1, 12))
def test_integrator(groups):
    p = panel(groups)
    rng = np.random.default_rng(groups)
    a = rng.normal(size=(groups, 6, 6)) * 0.25
    actual = integrate(a, p.x)

    def rhs(t, flat):
        return flow_field(flat.reshape(p.x.shape), a, p.x).ravel()

    ref = solve_ivp(
        rhs, (0, 1), np.zeros(actual.size), method="DOP853", rtol=1e-11, atol=1e-12, t_eval=[1.0]
    )
    assert ref.success
    np.testing.assert_allclose(actual.ravel(), ref.y[:, 0], atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("groups", (1, 12))
@pytest.mark.parametrize("kind", ("flow", "sine", "tanh", "kv"))
@pytest.mark.parametrize("bits", (4, 8))
def test_mlx_reader(groups, kind, bits):
    if kind == "kv" and groups == 1:
        return
    mx = pytest.importorskip("mlx.core")
    from network import forward, initialize, python_params, qat

    p = panel(groups)
    s = p.spec(kind, bits, 9)
    params = initialize(s, p, 7133)
    wire = encode_network(s, python_params(params), 8192)
    if kind != "kv":
        assert Payload(wire).used == neural_size(s)
    decoded = restore(wire, p.x if groups > 1 else None)
    evaluation = forward(qat(params, s), mx.array(p.x, mx.float32), s)
    np.testing.assert_allclose(np.array(evaluation), decoded, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("groups", (1, 12))
def test_width_maximal(groups):
    p = panel(groups)
    for c in caps(p):
        for kind in ("flow", "sine", "tanh"):
            for b in (4, 8):
                spec = largest(p, kind, b, c)
                assert neural_size(spec) <= c < neural_size(p.spec(kind, b, spec.m + 1))
