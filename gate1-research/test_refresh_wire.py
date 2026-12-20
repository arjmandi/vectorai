"""Bit-exact transmission across block boundaries, order changes and truncated paths."""

import numpy as np
import pytest
import torch
from angular_wire import inspect, read, write
from qa_wire import HEADER
from refresh_wire import BLOCK, restore
from refresh_wire import write as encode
from sign_forecast import evidence
from sign_packet import raw
from sign_refresh import PROGRAMS, Filter
from test_cavity import system
from test_pool import break_bytes
from turn_wire import finish


def example():
    torch.set_num_threads(1)
    p, g, x, w, pkt, public = system(28)
    net, d, prior = public
    public = (net.float(), d.float(), prior.float())
    x = p["expected"][g, 0]
    hi, _ = write(
        p, g, x, 184, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=4
    )
    return hi, p, public


@pytest.mark.parametrize("program", PROGRAMS)
def test_wire(program):
    full, p, public = example()
    data, r = encode(full, p, public, program, 146)
    assert r["interval"] // 8 + r["regions"] + r["header"] == len(data) == 146
    result, prob, mode, cost = restore(data, p, public)
    assert mode == program
    assert result[32:] == full[32 : len(result)]
    assert (
        r["signs"] == cost["extra"] and r["spare"] == cost["spare"] and r["calls"] == cost["calls"]
    )
    f, body = inspect(result)
    assert f[10] > BLOCK
    base = read(raw(f, body[: f[9]]), p)
    model = Filter(base, p, public)
    z = model.start
    ll = np.zeros_like(base["log_likelihood"], dtype=float)
    for partial in evidence(result, p, BLOCK):
        z, _ = model.forecast(program, z, ll)
        ll += partial
    z, q = model.forecast(program, z, ll)
    np.testing.assert_allclose(q, prob, atol=2.0e-6)
    assert cost["calls"] + cost["endpoint_calls"] == model.count
    for damaged in break_bytes(data):
        with pytest.raises(ValueError):
            restore(damaged, p, public)
    h = list(HEADER.unpack_from(data))
    h[11] ^= 1
    with pytest.raises(ValueError):
        restore(finish(h, data[32:]), p, public)


def test_empty_interval():
    full, p, public = example()
    k = inspect(full)[0][9]
    data, r = encode(full, p, public, "field", 32 + k)
    assert r["interval"] == 0
    assert restore(data, p, public)[0][32:] == full[32 : 32 + k + r["signs"] // 8]
    with pytest.raises(ValueError):
        encode(full, p, public, "field", 31 + k)
