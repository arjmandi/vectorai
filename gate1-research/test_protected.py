"""Intervention certificates, mass conservation, no hidden side bits."""

import numpy as np
import pytest
import torch
from counter_reader import compatible
from protected_map import RULES, Protected, limit, region, residual, rk_weights
from protected_wire import ARMS, flat, unpack, wrap
from relation_attention import WIDTH, Context
from relation_law import Flow
from test_pool import break_bytes
from test_relation import inputs
from zone_wire import read, tag, write


def test_local_match_is_necessary_but_insufficient():
    scores = torch.tensor([[1.0, -1.0, -1.0]] * 6)
    scores[3, 1] = 1.0
    scores[5, 2] = 4.0
    valid = torch.ones_like(scores, dtype=torch.bool)
    valid[4, 1:] = False
    valid[5, 2] = False
    agrees = torch.tensor(
        [[1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.bool
    )
    local = scores.masked_fill(~valid, -torch.inf).softmax(-1)
    top, fixed, gap = region(scores, local, valid, agrees)
    assert fixed.flatten().tolist() == [True, False, False, False, False, True]
    bad = torch.tensor([[0.0, 2.0, -3.0]] * 6)
    out = limit(bad, top, fixed, gap)
    assert out[0].tolist() == [0.0, -1.0, -3.0]
    assert torch.equal(out[~fixed[:, 0]], bad[~fixed[:, 0]])
    assert residual(out.masked_fill(~valid, -torch.inf).softmax(-1), top, fixed, gap) < 1.0e-6
    wrong = agrees.clone()
    wrong[4, 2] = True
    with pytest.raises(ValueError):
        region(scores, local, valid, wrong)
    valid[0] = False
    with pytest.raises(ValueError):
        region(scores, local, valid, agrees)


@pytest.mark.parametrize("h", [0.001, 0.0625, 0.75, 0.99999, 1.0])
def test_integrator_identity(h):
    x, a, b, c, d = np.random.default_rng(42).standard_normal((5, 23))
    k1 = a - x
    k2 = b - (x + h / 2 * k1)
    k3 = c - (x + h / 2 * k2)
    k4 = d - (x + h * k3)
    weights = np.array(rk_weights(h))
    assert weights.min() >= 0 and abs(weights.sum() - 1) < 1e-14
    np.testing.assert_allclose(
        x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4),
        weights @ np.stack([x, a, b, c, d]),
        rtol=0.0,
        atol=2.0e-15,
    )
    for z in [1.01, 0, -1]:
        with pytest.raises(ValueError):
            rk_weights(z)


def example():
    p, g, x = inputs(19)
    g[:4] = 13
    w, _ = write(p, g, x, 81, "active", "all")
    return p, tag(w, "field", False)


def test_wire_covers_exactly_the_arms():
    p, base = example()
    ref = read(base, p)
    records = set()
    for arm in ARMS:
        w = wrap(base, *arm)
        assert len(w) == len(base) and flat(w) == (arm, base)
        r, k, pkt = unpack(w, p)
        assert arm == (r, k)
        for key in ["signs", "g", "log_likelihood"]:
            np.testing.assert_array_equal(ref[key], pkt[key])
        records.add(w)
    assert len(records) == 24
    for bad in [base, w[:7], *break_bytes(w)]:
        with pytest.raises(ValueError):
            flat(bad)
    with pytest.raises(ValueError):
        wrap(tag(base, "field", True), "field", "protect")


@torch.inference_mode()
def test_original_maps_identical_and_constraints_preserved():
    torch.manual_seed(8)
    p, base = example()
    pkt = read(base, p)
    f = torch.randn(int(p["groups"].max()) + 1, WIDTH)
    f[0] = 0
    public = (Context().eval(), f, torch.from_numpy(p["prior"]))
    free = Flow(pkt, p, public)
    match = torch.as_tensor(compatible(p, pkt))
    top = free.local.argmax(1, keepdim=True)
    match[::2] = False
    match[::2].scatter_(1, top[::2], True)
    protected = Protected(pkt, p, public, match)
    mask = protected.fixed[:, 0]
    assert mask.sum() >= 1
    for method in RULES:
        ref = free.solve(method)
        ids, q, meta = protected.evaluate(method, "free")
        assert torch.equal(ref, q)
        assert torch.equal(ids, q.argmax(1))
        last, z, _ = protected.evaluate(method, "last")
        assert torch.equal(q, z)
        assert torch.equal(ids[~mask], last[~mask])
        for operation in ["hold", "protect"]:
            y, result, info = protected.evaluate(method, operation)
            assert info["excess"] < 1.0e-6
            assert info["calls"] == meta["calls"]
            assert info["reversals"] == 0 and torch.equal(y[mask], last[mask])
            if operation == "hold":
                torch.testing.assert_close(result[mask], free.local[mask])
            if method in ("frozen", "single"):
                assert torch.equal(result[~mask], q[~mask])
    with pytest.raises(ValueError):
        protected.evaluate("field", "protect", steps=1)
    with pytest.raises(ValueError):
        protected.evaluate("field", "arbitrary")
