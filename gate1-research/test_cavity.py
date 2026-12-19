"""Directional message exclusions, read-only profiles, and charged method identity."""

import numpy as np
import pytest
import torch
from angular_wire import read, write
from cavity_law import Cavity, infer
from cavity_wire import MODES, OPTIONS, flat, tag
from modifier_wire import write as redirect
from relation_attention import WIDTH, Context
from schedule_law import Schedule
from test_pool import break_bytes
from test_relation import inputs


def system(n=18, unique=False):
    torch.manual_seed(4263)
    p, g, x = inputs(n)
    if unique:
        g[:] = np.arange(n)
    else:
        g[:3] = 13
    w, _ = write(
        p, g, x, 76, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=128
    )
    model = Context().double().requires_grad_(False).eval()
    f = torch.randn(int(p["groups"].max()) + 1, WIDTH, dtype=torch.float64)
    f[0] = 0
    return p, g, x, w, read(w, p), (model, f, torch.from_numpy(p["prior"]))


@pytest.mark.parametrize("profile", ["full", "rise", "fall"])
@pytest.mark.parametrize("unique", [True, False])
def test_unexcluded_matches_simple(profile, unique):
    torch.set_num_threads(1)
    p, g, x, w, pkt, public = system(unique=unique)
    a = Schedule(pkt, p, public)
    b = Cavity(pkt, p, public, policy="ordinary")
    if unique:
        assert len(b.src) == 0
    torch.testing.assert_close(
        a.evolve(profile), b.evolve(profile)[: a.local.shape[0]], atol=2e-14, rtol=0.0
    )
    torch.testing.assert_close(
        a.cascade(profile), b.cascade(profile)[: a.local.shape[0]], atol=2e-14, rtol=0.0
    )


def test_return_cancellation():
    p, g, x, w, pkt, public = system()
    m = Cavity(pkt, p, public, policy="omit")
    r = int(torch.nonzero((m.src == 0) & (m.dst == 1))[0, 0])
    t = int(torch.nonzero((m.src == 0) & (m.dst == 2))[0, 0])
    q = m.local.clone()
    base = m.terms(q)[0]
    q[m.n + m.rev[r]] = m.valid[0] / m.valid[0].sum().double()
    changed = m.terms(q)[0]
    torch.testing.assert_close(base[m.n + r], changed[m.n + r], rtol=0.0, atol=1.0e-13)
    assert (base[m.n + t] - changed[m.n + t]).abs().max() > 0.01
    assert (base[0] - changed[0]).abs().max() > 0.01


def test_cavity_wire():
    p, g, x, w, _, _ = system()
    bank = np.column_stack(
        [np.arange(int(p["groups"].max()) + 1) % 7, np.zeros(int(p["groups"].max()) + 1, int)]
    )
    base, _ = redirect(w, p, bank, x, 4, "frequency")
    assert len(OPTIONS) == len(set(OPTIONS)) < 256
    for key in OPTIONS:
        buf = tag(base, key)
        assert len(buf) == len(w)
        choice, rest = flat(buf)
        assert choice == key and rest[32:] == base[32:]
    for damaged in break_bytes(buf):
        with pytest.raises(ValueError):
            flat(damaged)


@pytest.mark.parametrize("key", MODES)
def test_inference(key):
    p, g, x, w, pkt, public = system()
    # Use double precision to match this synthetic shared bank.
    q, info = infer(
        pkt, p, public, "rise", "time" if key == "long" else key, MODES[key], dtype=torch.float64
    )
    assert info["minimum"] >= 0 and info["sum_error"] < 1.0e-12
    np.testing.assert_allclose(q.sum(1), 1)
    assert info["calls"] == dict(single=1, frozen=1, field=32).get(key, MODES[key])
