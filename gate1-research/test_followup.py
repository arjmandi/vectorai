"""Independent checks for precision, counts, new attention, and the natural-text writing path."""

import math
from fractions import Fraction
from types import SimpleNamespace

import certificate
import completion_code as cp
import context_code as context
import margin
import matching_code as mc
import matching_fit
import numpy as np
import pytest
import rate_limit
import scene_codec as sc
import style_code as style
import torch
from aligned_write import full_law
from factor_lab import law
from prose_data import swap
from prose_report import compare, resample
from test_research import corrupt

import factor_code as fc


@pytest.mark.parametrize("bits,method", [(8, "omp"), (16, "rms")])
def test_matching_packet(bits, method):
    rng = np.random.default_rng(7192)
    a = rng.normal(size=(12, mc.SLOTS[bits], 32))
    b = rng.normal(size=a.shape[:-1])
    v = rng.normal(size=a.shape)
    q = rng.normal(size=(5, 12, 32))
    wire = mc.encode(a, b, v, bits, method)
    assert len(wire) == 32768
    keys, bias, values = mc.decode(wire)
    np.testing.assert_array_equal(keys, mc.quant(a, bits)[1])
    np.testing.assert_array_equal(values, mc.quant(v, bits)[1])
    np.testing.assert_allclose(bias, b, rtol=6e-4)
    p = np.exp(np.einsum("qhd,hnd->qhn", q, keys) / np.sqrt(32) + bias)
    check = np.einsum("qhn,hnd->qhd", p / p.sum(-1, keepdims=True), values)
    np.testing.assert_allclose(mc.solve(wire, q), check, rtol=1.0e-10, atol=1.0e-12)
    for bad in corrupt(wire):
        with pytest.raises(ValueError):
            mc.decode(bad)


def test_select_compact_keys():
    columns = np.eye(5)
    y = np.array([0.5, 1.3, 1.0, 2.0, 0.4])
    result = matching_fit.omp(columns, y, {1, 3, 5})
    for count, (ids, b, tries) in result.items():
        assert tries == count
        np.testing.assert_array_equal(ids, np.argsort(-y)[:count])
        np.testing.assert_allclose(np.exp(b), y[ids])
    for n in (0, 10):
        np.testing.assert_allclose(matching_fit.nnls(columns, y, n), y)
    with pytest.raises(ArithmeticError):
        matching_fit.omp(columns, y, {6})


def test_exact_certificate():
    # Two equal feature vectors with opposed required labels.
    x = np.array([[1.0, -2.0], [-1.0, 2.0], [1.0, 1.0], [-1.0, -1.0]])
    weights = certificate.certify(x)
    certificate.exact_check(x, weights)
    with pytest.raises(AssertionError):
        certificate.exact_check(x, [weights[0] + Fraction(1, 10**40), *weights[1:]])


def test_exact_volume():
    # For B=0 the bound is tight and equals the random guessing loss.
    for sizes in ((3, 2, 4), (2,) * 8, (2, 5, 4, 3, 2, 6)):
        v = rate_limit.volume(sizes, math.prod(sizes), 0)
        assert v["first_nonbinding"] == len(sizes)
        assert v["mean_errors_lower"] == pytest.approx(sum(1 - 1 / k for k in sizes))
    assert rate_limit.volume((2,) * 4, 16, 4)["mean_errors_lower"] == 0
    assert rate_limit.volume((2,) * 4, 16, 1)["mean_errors_lower"] == pytest.approx((14 + 6) / 16)


def test_style_brute_force(monkeypatch):
    # Small state count forces paths to merge.
    monkeypatch.setattr(style, "STATES", 8)
    rng = np.random.default_rng(4321)
    cost = rng.random((14, 5))
    step, shrink = style.plan(2, 8)
    assert len(step) == 14 and step.sum() == 8
    assert (shrink > 0).all() and (shrink < 1).all()
    wire, value = style.viterbi(cost, step)

    def energy(blob):
        seq = style.sequence(blob, step)
        assert (seq < np.tile(sc.STYLE, 2)).all()
        return cost[np.arange(14), seq].sum()

    assert energy(wire) == pytest.approx(value)
    assert value == pytest.approx(min(energy(bytes([i])) for i in range(256)))
    with pytest.raises(ValueError):
        style.sequence(wire + b"\x01", step)
    plan, _ = style.plan(420, 3008)
    assert plan.sum() == 3008 and plan.min() >= 0 and plan.max() <= 3


def test_contrast_boundaries():
    tok = SimpleNamespace(token_to_id={"now": 10, "not": 11}.get)
    raw = "Now, not now2 Xnot now."
    labels, edits = swap(
        raw, [10, 11, 10, 11, 10], [(0, 3), (5, 8), (9, 12), (15, 18), (19, 22)], tok
    )
    np.testing.assert_array_equal(labels, [11, 10, 10, 11, 11])
    assert edits == [(0, 3, "not"), (5, 8, "now"), (19, 22, "not")]


def test_group_resample_and_reselection():
    w = resample(["one", "two", "one", "three"])
    assert w.shape == (10001, 4)
    np.testing.assert_array_equal(w[:, 0], w[:, 2])
    np.testing.assert_array_equal(w[:, [0, 1, 3]].sum(1), 3)
    rises = np.arange(10001) % 2
    r = compare(np.ones(10001) * 0.6, {"a": rises, "b": 1 - rises}, 1)
    assert r["gain"] == r["lo"] == r["hi"] == pytest.approx(-0.4)
    assert r["winner_draws"] == 5000 and not r["passed"]


@pytest.mark.parametrize("method", context.METHODS)
def test_differentiable_writer(method):
    rng = np.random.default_rng(882)
    d, h = 5, 9
    z = rng.normal(size=(16, d))
    spec = dict(a=(d * (2 if method == "point" else 5), h), b=(h,), c=(h, d), d=(d,), att=(d, 6))
    params = {
        f"{i}_{name}": rng.normal(size=dim) * 0.1 for i in range(4) for name, dim in spec.items()
    }
    tensors = {k: torch.from_numpy(v) for k, v in params.items()}
    x = torch.tensor(z, requires_grad=True)
    res = full_law(x, tensors, method)
    np.testing.assert_allclose(
        context.predict(z, params, method), res.detach().numpy(), atol=1.0e-12
    )
    (grad,) = torch.autograd.grad(res.square().sum(), x)
    u = rng.normal(size=z.shape)

    def val(h):
        return (context.predict(z + h * u, params, method) ** 2).sum()

    np.testing.assert_allclose(
        (grad.numpy() * u).sum(), (val(1.0e-5) - val(-1.0e-5)) / 2.0e-5, rtol=1e-7, atol=1e-8
    )


def test_projection_and_margin_wire(monkeypatch):
    rng = np.random.default_rng(174)
    grid = fc.Grid(np.array([[i % 3, i % 4] for i in range(12)]))
    ids = np.arange(30)
    wire = fc.encode(grid, ids, rng.normal(size=(len(ids), 24)) * 0.02, "linear", 5, 1024, 0)
    _, _, coef, _ = fc.read(wire)
    scale, bits, limit, _, _ = margin.bounds(wire)
    assert bits == 5 and limit == 15
    values = np.rint(coef / scale[:, None]).astype(int)
    assert margin.encode(wire, values) == wire
    values[0, 0] = limit + 1
    with pytest.raises(ValueError):
        margin.encode(wire, values)
    bank = rng.normal(size=(36, 24)) * 0.02
    monkeypatch.setattr(cp, "bank", lambda _: bank)
    for m in cp.METHODS:
        new = cp.encode(wire, m, 0.04, 0.5)
        assert new[32:] == wire[32:]
        g, index, z, reader, temp, t = cp.read(new)
        np.testing.assert_allclose(z, law.A * grid.expand(ids, coef))
        assert (reader, temp, t) == (m, 0.04, 0.5)
        op = cp.Map(g, index, z, None)
        recon = cp.solve(new, None)
        assert np.isfinite(recon).all() and recon.shape == (108, 24)
        if m in ("ode", "once", "iterate", "frozen_mass"):
            np.testing.assert_allclose(op.project(recon), z, atol=1.0e-10)
            assert np.linalg.norm(recon - z) > 1.0e-5
        if m == "ode":
            test = z.copy()
            test[0] += 0.12
            diff = op.field(z, temp, project=False) - op.field(test, temp, project=False)
            assert np.linalg.norm(diff[9:]) > 1.0e-10
        for bad in corrupt(new):
            with pytest.raises(ValueError):
                cp.read(bad)
