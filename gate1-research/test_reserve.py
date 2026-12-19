"""Regression tests for the location/actor allocation and its reader."""

import numpy as np
import pytest
import reserve_wire as rw
import window_wire as ww
from test_research import corrupt
from test_window import mini


def test_precedence():
    for n in (0, 1, 23, 80, 419, 940):
        for na in (0, 1, 7, 37, 365):
            critical = n // 2
            end = ww.binary_width(n) + (na + 3) // 4
            for b in range(end + 1):
                k, a = rw.allocation(b, n, na, critical)
                assert ww.binary_width(k) + (a + 3) // 4 <= b
                if b < ww.binary_width(critical):
                    assert k < critical and not a
                elif b < ww.binary_width(critical) + (na + 3) // 4:
                    assert k == critical and a == 4 * (b - ww.binary_width(critical))
                else:
                    assert a == na and k == ww.fit_count(b - (a + 3) // 4, n)


def test_dropped_actors():
    f, off, p = mini()
    peers = ww.PEERS
    moving = np.array([[0, peers[i % 4], (2 * i) % 6, -1, -1] for i in range(13)])
    start = off[2]
    off = np.asarray(off) + np.array([0, 0, len(moving), len(moving)])
    f = np.concatenate((f[:start], moving, f[start:]))
    entropy = ww.simplify(rw.split(f, off))
    p["cells5"] = np.unique(entropy[off[1] : off[2]], axis=0)
    movement = np.unique(moving, axis=0)
    p["facts5"] = np.unique(np.concatenate((p["facts5"], movement, ww.simplify(movement))), axis=0)
    p["means5"] = np.random.default_rng(42).standard_normal((len(p["facts5"]), 1536)).astype("f4")
    p["unseen"] = np.full(1536, -999, dtype="f4")
    full, cost = rw.fit(f, off, p, 2048)
    base = 32 + sum(cost["events"]) + cost["patch"]
    assert cost["omitted"] == cost["shortfall"] == 0
    assert cost["known"] == len(moving) and cost["actors"] == 4
    np.testing.assert_array_equal(rw.initial(full, p)[0], ww.estimates(f, off, p))
    with pytest.raises(ValueError):
        rw.fit(f, off, p, base - 1)
    for extra in range(7):
        wire, c = rw.fit(f, off, p, base + extra, "ode")
        assert c["actors"] + c["rooms"] + c["padding"] == extra
        if not extra:
            assert c["shortfall"] > 0
        z, o, _, m, pro = rw.initial(wire, p)
        np.testing.assert_array_equal(o, off)
        assert m == "ode" and pro == "priority"
        assert int((z[:, 0] == -999).sum()) == c["omitted"]
        for bad in corrupt(wire):
            with pytest.raises(ValueError):
                rw.initial(bad, p)
