"""Independent finite tests of the support and all-depth inequalities."""

import numpy as np
import pytest
import torch
from angular_wire import read, write
from margin_law import Envelope, certify, inequalities, support, tanh_envelope
from relation_attention import HEADS, SIZE, WIDTH, Context
from relation_law import Flow
from test_relation import inputs


def test_tanh_bound():
    radii = np.r_[0.0, np.geomspace(1.0e-8, 1.0e4, 191)]
    linear, error = tanh_envelope(radii)
    z = np.linspace(-1, 1, 12001)[:, None] * radii[None, :]
    assert np.max(np.abs(np.tanh(z) - z * linear) - error) < 1.0e-14


def test_independent_head_product():
    from itertools import product

    rng = np.random.default_rng(42)
    points = rng.normal(size=(4, HEADS * SIZE))
    d = rng.normal(size=(7, HEADS * SIZE))
    all_x = np.array(
        [
            np.concatenate([points[a, h * SIZE : (h + 1) * SIZE] for h, a in enumerate(j)])
            for j in product(range(len(points)), repeat=HEADS)
        ]
    )
    np.testing.assert_allclose(support(d, points), (d @ all_x.T).max(1), atol=1.0e-13)


@pytest.mark.parametrize("seed", [17, 31, 42])
def test_gap(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    p, g, x = inputs(19)
    g[:7] = 13
    w, _ = write(p, g, x, 99, level=1, gain=12, slope=24.0, profile="active", shift=384)
    pkt = read(w, p)
    net = Context().eval().requires_grad_(False)
    u = torch.randn(int(p["groups"].max()) + 1, WIDTH)
    u[0] = 0
    public = (net, u, torch.randn(*p["groups"].shape))
    flow = Flow(pkt, p, public, dtype=torch.float64)
    a, i, j, delta, rhs = inequalities(flow)
    bound = Envelope(flow)
    high = np.minimum(*(bound.upper(delta, k, rhs) for k in (True, False)))
    for _ in range(10):
        y = torch.as_tensor(rng.exponential(size=flow.valid.shape)) * flow.valid
        y = y / y.sum(1, keepdim=True)
        msg = flow.weight * flow.message(y).numpy()
        assert np.all(msg[i, j] - msg[i, a[i]] <= high + 1.0e-10)
        state = flow.like.numpy() + np.log(np.maximum(1.0e-30, flow.prior(y).numpy())) + msg
        assert np.all(state[i, a[i]] - state[i, j] >= rhs - high - 1.0e-10)
    r = certify(pkt, p, public)
    assert r["passes"].any()
    q = flow.integrate(steps=64)
    np.testing.assert_array_equal(q.numpy().argmax(axis=1)[r["passes"]], a[r["passes"]])
