"""Check the shortest code, byte alignment, truncation and integrity for every predictor."""

import numpy as np
import pytest
from angular_wire import inspect
from compact_wire import write as old
from feed_wire import PROGRAMS, SIZE, header, restore, write
from sign_refresh import PROGRAMS as BASE
from test_refresh_wire import example


@pytest.mark.parametrize("name", PROGRAMS)
def test_shortest(name):
    w, p, public = example()
    data, r = write(w, p, public, name)
    assert r["interval"] == 8 * (len(data) - SIZE - r["regions"])
    assert r["interval"] == 8 * ((r["exact_bits"] + 7) // 8)
    full, mode, q, info = restore(data, p, public)
    assert full == w and name == mode
    assert abs(info["spare"] - r["spare"]) < 2e-10
    assert r["calls"] == info["calls"]
    np.testing.assert_allclose(q.sum(1), 1.0, atol=2e-6)
    exact, stats = write(w, p, public, name, len(data))
    assert data == exact
    smaller, meta = write(w, p, public, name, len(data) - 1)
    assert meta["signs"] < stats["signs"]
    prefix, key, *_ = restore(smaller, p, public)
    assert prefix[32:] == w[32 : len(prefix)] and key == name
    if name in BASE:
        orig, ref = old(w, p, public, name, 128)
        new, changed = write(w, p, public, name, 128)
        assert orig[12:] == new[12:] and changed == ref


def test_rejection():
    w, p, public = example()
    data, meta = write(w, p, public, "restart_force")
    assert len(data) == SIZE + inspect(w)[0][9] + meta["interval"] // 8
    for i in [0, 8, 11, len(data) - 1]:
        a = bytearray(data)
        a[i] ^= 1
        with pytest.raises(ValueError):
            restore(bytes(a), p, public)
    for bad in [data[:-1], bytes(11), bytes(100)]:
        with pytest.raises(ValueError):
            header(bad)
    with pytest.raises(ValueError):
        write(w, p, public, "prior", 10)
    with pytest.raises(ValueError):
        write(w, p, public, "not_a_method", 120)
