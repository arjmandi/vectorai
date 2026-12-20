"""Directional sign roundtrip, global fixtures and predictable threshold geography."""

import angular_wire
import numpy as np
import pytest
from test_pool import break_bytes
from test_relation import inputs
from turn_planes import GRID, butterfly
from turn_wire import finish, values
from zone_planes import PLANS, acquire, enabled
from zone_wire import inspect, read, tag, write


@pytest.mark.parametrize("profile,mask", PLANS)
def test_zone(profile, mask):
    p, g, x = inputs(41)
    cap = 121
    w, rate = write(p, g, x, cap, profile, mask)
    y = read(tag(w, "field", True), p)
    assert (
        len(w) == cap
        and rate["signs"]
        + rate["rounding"]
        + 8 * (rate["header"] + rate["regions"] + rate["padding"])
        == cap * 8
    )
    assert y["soft"] and y["method"] == "field" and y["profile"] == profile and y["mask"] == mask
    np.testing.assert_array_equal(y["g"], g)
    assert (y["center"][~enabled(g, mask)] == 0).all()
    active = y["signs"] != 0
    assert active.sum() == rate["signs"]
    expected = butterfly(x, 1)[:, 0] * GRID / np.sqrt(2) >= y["center"]
    np.testing.assert_array_equal(expected[active], (y["signs"] == 1)[active])
    if mask in ("all", "none"):
        raw, _ = angular_wire.write(
            p,
            g,
            x,
            cap,
            level=1,
            gain=12,
            slope=24.0,
            profile=profile,
            shift=384 if mask == "all" else 0,
            divisor=128,
        )
        assert w[32:] == raw[32:]
        u = angular_wire.read(raw, p)
        for k in ("g", "signs", "center", "log_likelihood"):
            np.testing.assert_array_equal(u[k], y[k])
    for broken in break_bytes(w):
        with pytest.raises(ValueError):
            read(broken, p)


def test_integrity():
    p, g, x = inputs(17)
    wire, _ = write(p, g, x, 123, "active", "first")
    f, b = inspect(wire)
    for k, j in ((8, len(PLANS)), (11, 2), (2, 255), (3, 255), (10, 0)):
        new = list(f)
        new[k] = j
        with pytest.raises(ValueError):
            read(finish(new, b), p)
    with pytest.raises(ValueError):
        write(p, g, x, 32, "active", "first")
    with pytest.raises(ValueError):
        read(wire[:12], p)
    with pytest.raises(ValueError):
        tag(wire, "field", 2)


def test_independent_inputs():
    p, g, x = inputs(9)
    q = values(p, g, 1, 12)
    assert enabled(g, "first").sum() == 5 and enabled(g, "last").sum() == 4
    np.testing.assert_array_equal(enabled(g, "odd"), ~enabled(g, "even"))
    for opts in ({}, {"x": x, "bits": [1]}, {"bits": [2]}):
        with pytest.raises(ValueError):
            acquire(q, g, 1, "active", "first", **opts)
    with pytest.raises(ValueError):
        enabled(g, "unknown")
    s, c, b = acquire(q, g, 0, "active", "last", x=x)
    assert not s.any() and not c.any() and not len(b)
