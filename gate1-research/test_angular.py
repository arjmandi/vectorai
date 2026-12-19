"""Wire tests on synthetic directions. No calibration assets or dataset files are needed."""

import numpy as np
import pytest
import relation_wire
from angular_planes import acquire
from angular_wire import read, tag, write
from test_pool import break_bytes
from test_relation import inputs
from turn_planes import GRID, butterfly
from turn_wire import values


@pytest.mark.parametrize("profile", ["active", "broad"])
@pytest.mark.parametrize("shift", [0, 384, 768])
def test_exact_translations(profile, shift):
    p, g, x = inputs(41)
    cfg = dict(level=2, gain=12, slope=24.0, profile=profile)
    for cap in (126, 512):
        w, r = write(p, g, x, cap, shift=shift, **cfg)
        assert len(w) == cap
        assert (
            8 * (r["header"] + r["regions"] + r["padding"]) + r["signs"] + r["rounding"] == 8 * cap
        )
        pkt = read(tag(w, "field", True), p)
        np.testing.assert_array_equal(g, pkt["g"])
        assert pkt["method"] == "field" and pkt["soft"]
        c, s = pkt["center"], pkt["signs"]
        observed = s != 0
        assert observed.sum() == r["signs"]
        assert np.count_nonzero(c) == r["translated"]
        assert np.isin(c, [-shift, 0, shift]).all()
        expected = butterfly(x, cfg["level"])[:, 0] * GRID / 2 >= c
        np.testing.assert_array_equal(expected[observed], (s == 1)[observed])
        if not shift:
            old, _ = relation_wire.write(p, g, x, cap, **cfg)
            assert w[32:] == old[32:]
            np.testing.assert_array_equal(
                pkt["log_likelihood"], relation_wire.read(old, p)["log_likelihood"]
            )
        for bad in break_bytes(w):
            with pytest.raises(ValueError):
                read(bad, p)


def test_no_hidden_measurements():
    p, g, x = inputs(29)
    q = values(p, g, 1, 12)
    z, c, b = acquire(q, 1, 12, 13, "active", 384, x=x)
    u, d, _ = acquire(q, 1, 12, 13, "active", 384, bits=b)
    np.testing.assert_array_equal(c, d)
    np.testing.assert_array_equal(z, u)
    with pytest.raises(ValueError):
        acquire(q, 1, 12, 13, "active", 384, x=x, bits=b)
    with pytest.raises(ValueError):
        acquire(q, 1, 12, 13, "active", 384, bits=b[:-1])
    with pytest.raises(ValueError):
        acquire(q, 1, 12, 13, "active", 384, bits=np.full_like(b, 2))


@pytest.mark.parametrize("divisor", [2, 4, 8, 16, 32, 128, 0])
def test_scheduling_charge(divisor):
    p, g, x = inputs(131)
    cfg = dict(level=1, gain=12, slope=24.0, profile="active", shift=384)
    w, rate = write(p, g, x, 300, divisor=divisor, **cfg)
    pkt = read(w, p)
    assert len(w) == 300 and pkt["divisor"] == divisor
    z = butterfly(x, 1)[:, 0] / np.sqrt(2.0)
    measured = pkt["signs"] != 0
    assert measured.sum() == rate["signs"]
    np.testing.assert_array_equal(
        (z * GRID >= pkt["center"])[measured], (pkt["signs"] > 0)[measured]
    )
