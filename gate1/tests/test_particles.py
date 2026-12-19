from dataclasses import replace

import numpy as np
import particles as p
import particles_mlx as fast
import pytest
from record import grid


def small(kind, bits=4, n=128, seed=192):
    rng = np.random.default_rng(seed)
    spec = p.Shape(kind, bits, 8, 6, 16, n)
    par = {k: rng.normal(size=dim) * 0.2 for k, dim in spec.shapes.items()}
    return p.encode(spec, par, spec.used + 9)


@pytest.mark.parametrize("kind", p.KINDS)
@pytest.mark.parametrize("bits", (4, 6, 8))
def test_round_trip(kind, bits):
    spec = p.widest(kind, bits, 24, 8, 2000, 1169)
    assert spec.used <= 1169 < replace(spec, p=spec.p + 2).used
    wire = small(kind, bits)
    s, w = p.read(wire)
    assert s.kind == kind and s.bits == bits and s.used == len(wire) - 9
    assert p.encode(s, w, len(wire)) == wire
    for damaged in (wire + b"\x01", wire[:40], wire[:37] + bytes([wire[37] ^ 1]) + wire[38:]):
        with pytest.raises(ValueError):
            p.read(damaged)


@pytest.mark.parametrize("kind", p.KINDS)
def test_interior_and_extra(kind):
    data = small(kind)
    s, par = p.read(data)
    centers = (np.arange(s.n) + 0.5) / s.n
    np.testing.assert_allclose(grid(s.n, s.p)[0], p.features(centers, s.n, s.p), atol=2e-12)
    full = p.solve(data)
    both = p.solve(data, extra=centers[[19, 31, 86]])
    np.testing.assert_allclose(both[:, : s.n], full, atol=2e-12)
    np.testing.assert_allclose(both[:, s.n :], full[:, [19, 31, 86]], atol=2e-12)
    assert p.solve(data, extra=np.array([0.0, 0.132, 1.0])).shape == (1, s.n + 3, s.a)
    for kernel in (False, True):
        np.testing.assert_allclose(fast.solve(data, fused=kernel), full, atol=1.5e-5, rtol=3e-4)


@pytest.mark.parametrize("mode", p.MODES)
def test_interventions(mode):
    data = small("evolving", n=256)
    regular = p.solve(data, mode=mode)
    np.testing.assert_allclose(regular, fast.solve(data, mode=mode), atol=2e-6, rtol=1e-4)
    if mode == "permuted":
        idx = np.random.default_rng(46129).permutation(256)
        np.testing.assert_allclose(regular, p.solve(data)[:, idx], atol=1e-13)
    if mode == "uniform":
        assert np.max(np.abs(regular)) < 1e-12


def test_constancy_and_asymmetry():
    s, w = p.read(small("evolving"))
    n = s.n
    m = s.p + s.a
    one = np.ones((n, m))
    init = one[:, s.a :]
    f = p.rhs(one, s, w, init)
    np.testing.assert_allclose(f, np.tile(f[:1], (n, 1)), atol=1e-14)
    zero = np.zeros_like(one)
    r = np.unravel_index(abs(w["v"][:, s.a :]).argmax(), (s.a, s.p))
    e = np.eye(m)

    def derivative(i, j):
        eps = 1e-5
        a = zero.copy()
        a[i] = e[j] * eps
        return (p.rhs(a, s, w, init) - p.rhs(-a, s, w, init)) / (2 * eps)

    i, j = r[0], r[1] + s.a
    assert w["v"][i, j] != 0
    np.testing.assert_allclose(derivative(0, j)[1, i], w["v"][i, j] / n)
    assert derivative(1, i)[0, j] == 0


def test_contraction_example():
    data = small("evolving", seed=342)
    s, weights = p.read(data)
    weights["q"][:] = 0
    wire = p.encode(s, weights, len(data))
    # With uniform weights the mean alone drives c. The public Fourier grid has mean zero.
    np.testing.assert_allclose(p.solve(wire), 0, atol=1e-12)
    np.testing.assert_allclose(p.solve(data), p.solve(data, reference=True), atol=3e-6)


def test_subsample_diagonal():
    import mlx.core as mx

    q = mx.zeros((6, 4))
    scores = mx.softmax(fast.logits(q, q, float(np.log(5 / 10))), axis=-1)
    np.testing.assert_allclose(np.diag(np.array(scores)), 1 / 11, atol=1e-7)
    np.testing.assert_allclose(np.array(scores).sum(axis=1), 1, atol=1e-7)


def test_train():
    from particles_train import train

    s = p.widest("evolving", 4, 24, 8, 128, 1169)
    target = np.random.default_rng(42).standard_normal((s.n, s.a))
    (score, wire), trace = train(target, s, 1169, iterations=9, batch=64, correction=True)
    assert score == min(t["rrse"] for t in trace)
    assert p.read(wire)[0] == s
