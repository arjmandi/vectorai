"""Directional dependence, locality of causal forecasts, and block accounting."""

import numpy as np
import pytest
import torch
from angular_wire import inspect, read
from sign_forecast import evidence, scan
from sign_law import likelihood
from sign_packet import raw
from sign_refresh import PROGRAMS, Filter
from sign_stream import SLOPE
from test_cavity import system


def synthetic():
    torch.set_num_threads(1)
    p, g, x, w, pkt, public = system()
    f, body = inspect(w)
    base = raw(f, body[: f[9]])
    blank = read(base, p)
    net = Filter(blank, p, public, torch.float64)
    return net, p, w, blank, pkt, public


@pytest.mark.parametrize("program", PROGRAMS)
def test_forecast(program):
    m, p, w, blank, pkt, public = synthetic()
    parts = evidence(w, p, 43)
    ll, n = likelihood(pkt, blank, p, SLOPE)
    assert len(parts) == (n + 42) // 43
    np.testing.assert_allclose(sum(parts), ll, atol=2e-12, rtol=1e-14)
    start = m.start.clone()
    out, q = m.forecast(program, start, ll)
    valid = m.model.valid
    np.testing.assert_allclose(q.sum(1), 1)
    assert np.all(q[~valid[: len(q)].numpy()] == 0)
    assert out[~valid].count_nonzero() == 0
    torch.testing.assert_close(out.sum(-1), torch.zeros_like(out[:, 0]), atol=1e-10, rtol=1e-10)
    r = scan(m, parts, program)
    s = scan(m, [*parts[:-1], parts[-1] * 0.1], program)
    assert r["stages"][:-1] == s["stages"][:-1]
    assert r["calls"] == len(parts) * dict(prior=0, single=1, frozen=1, stack=4).get(program, 8)
    torch.testing.assert_close(m.start, start)


def test_neighbor_response_and_refinement():
    m, p, w, blank, pkt, public = synthetic()
    obs = np.zeros(m.model.p0.shape)
    o1, p1 = m.forecast("field", m.start, obs, steps=16)
    obs[0, 0] = 10.0
    o2, p2 = m.forecast("field", m.start, obs, steps=16)
    assert np.max(np.abs(p2[1:] - p1[1:])) > 1e-5
    a, q = m.forecast("field", m.start, obs, steps=2)
    b, r = m.forecast("field", m.start, obs, steps=4)
    assert np.linalg.norm(r - p2) < np.linalg.norm(q - p2)
    assert not torch.equal(o2, o1)
    base = m.attach(obs)
    torch.testing.assert_close(m.center(base), m.center(base + 2.0))
    with pytest.raises(ValueError):
        Filter(pkt, p, public)
    with pytest.raises(ValueError):
        m.attach(obs * np.nan)
    with pytest.raises(ValueError):
        m.advance("unknown", m.start, base)
    with pytest.raises(ValueError):
        evidence(w, p, 0)


def test_asymmetric_edge_force():
    m, p, w, blank, pkt, public = synthetic()
    case = m.model

    def edge(a, b):
        sel = (case.src == a) & (case.dst == b)
        return int(torch.nonzero(sel)[0, 0]) + case.n

    a, b = edge(1, 0), edge(2, 1)
    obs = m.attach(np.zeros_like(blank["log_likelihood"]))
    base = m.drift(m.start, obs)

    def change(source, target):
        shifted = m.start.clone()
        shifted[source, 0] += 1.0e-4
        shifted[source, 1] -= 1.0e-4
        return float((m.drift(shifted, obs)[target] - base[target]).abs().max())

    assert change(b, a) > 1.0e-9
    assert change(a, b) == 0.0
