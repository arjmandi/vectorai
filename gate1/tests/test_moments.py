import numpy as np
import pytest
from moments import CAP, HEADS, KINDS, D, encode, read, solve, used, width


def make_params(bits):
    rng = np.random.default_rng(411)
    stats = (
        rng.normal(size=(HEADS, D)) * 0.1,
        rng.normal(size=(HEADS, D)) * 0.2,
        rng.normal(size=(HEADS, D, D)) * 0.05,
    )
    r = width(bits)
    params = {
        "mu": stats[1],
        "w": stats[2],
        "b": rng.normal(size=(HEADS, r)) * 0.08,
        "d": rng.normal(size=(HEADS, r, D)) * 0.1,
        "c": rng.normal(size=(HEADS, r, D)) * 0.02,
    }
    return stats[0].astype("<f2").astype(float), params


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bits", (4, 6, 8))
def test_exact_budget_and_readout(kind, bits):
    center, params = make_params(bits)
    r = width(bits)
    assert used(r, bits) <= CAP < used(r + 1, bits)
    wire = encode(params, center, kind, bits)
    assert len(wire) == CAP
    m, b, q0, p = read(wire)
    assert (m, b) == (kind, bits)
    np.testing.assert_array_equal(q0, center)
    np.testing.assert_array_equal(solve(wire, center[None])[0], p["mu"])
    altered = bytearray(wire)
    altered[65] ^= 1
    with pytest.raises(ValueError):
        read(bytes(altered))


@pytest.mark.parametrize("kind", KINDS)
def test_moment_writer(kind):
    mx = pytest.importorskip("mlx.core")
    from moments_fit import forward, rounded_par

    center, params = make_params(6)
    w = encode(params, center, kind, 6)
    q = np.random.default_rng(112).normal(size=(9, HEADS, D))
    target = solve(w, q)
    p = rounded_par({k: mx.array(t, mx.float32) for k, t in params.items()}, 6)
    pred = forward(p, mx.array(q - center, mx.float32), kind)
    np.testing.assert_allclose(np.array(pred), target, atol=2e-6)
    if kind == "closure":
        np.testing.assert_allclose(solve(w, q, reference=True), target, atol=2e-5)


def test_tilt_identities():
    rng = np.random.default_rng(775)
    k = rng.normal(size=(137, D))
    v = rng.normal(size=(137, D))
    q, x = rng.normal(size=(2, D))
    a = k @ x / np.sqrt(D)

    def prob(t):
        log = k @ (q + t * x) / np.sqrt(D)
        z = np.exp(log - log.max())
        return z / z.sum()

    p = prob(0)
    z = p @ v
    first = p @ (v * (a - p @ a)[:, None])
    second = (p * (a - p @ a) ** 2) @ (v - z)
    eps = 0.0001
    plus, minus = prob(eps) @ v, prob(-eps) @ v
    np.testing.assert_allclose((plus - minus) / (2 * eps), first, atol=2e-8)
    np.testing.assert_allclose((plus + minus - 2 * z) / eps**2, second, atol=2e-7)
