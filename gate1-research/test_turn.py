"""Wire validation and independent numerical checks on small public tensors."""

import itertools

import numpy as np
import pytest
import turn_range
import turn_static
import turn_wire
from qa_rate import SCALE
from test_pool import break_bytes
from test_surface import sample
from turn_neural import beam
from turn_planes import constants, table


@pytest.mark.parametrize("concentration", turn_range.CONCENTRATIONS)
def test_adaptive_entropy(concentration):
    p, g, _ = sample(223)
    for indices in (g, np.arange(1), np.ones(127, int), np.arange(1024), np.repeat([0, 1023], 87)):
        w = turn_range.encode(indices, p["count"], concentration)
        np.testing.assert_array_equal(
            turn_range.decode(w, len(indices), p["count"], concentration), indices
        )
        for t in (w[:-1], w + b"\x00"):
            with pytest.raises(ValueError):
                turn_range.decode(t, len(indices), p["count"], concentration)
    assert p["count"].sum() == SCALE


def test_repeated_regions_save_bits():
    p, g, _ = sample(200)
    g[:] = 7
    a, w = turn_range.shortest(g, p["count"])
    assert a > 0
    assert len(w) < len(turn_range.encode(g, p["count"], 0))
    np.testing.assert_array_equal(g, turn_range.decode(w, len(g), p["count"], a))


@pytest.mark.parametrize("level,gain,cap", [(1, 12, 120), (0, 6, 137), (3, 3, 2000)])
def test_turn_packet(level, gain, cap):
    p, g, x = sample(44)
    g[1:12] = g[0]
    p.update(constants(p))
    p[f"cdf{gain}"] = table(gain)
    w, r = turn_wire.write(p, g, x, cap, "field", level, gain)
    assert len(w) == cap
    assert (r["header"] + r["regions"] + r["padding"]) * 8 + r["signs"] + r["rounding"] == 8 * cap
    restored = turn_wire.read(w, p)
    assert restored["level"] == level and restored["gain"] == gain
    np.testing.assert_array_equal(restored["g"], g)
    assert (
        turn_wire.tag(w, "direct", True)
        == turn_wire.write(p, g, x, cap, "direct", level, gain, soft=True)[0]
    )
    for mode in turn_wire.METHODS:
        q, calls = turn_wire.posterior(restored, p, mode)
        np.testing.assert_allclose(q.sum(1), 1.0, atol=1.0e-9)
        assert np.isfinite(q).all() and q.min() >= 0 and calls >= 0
    for bad in break_bytes(w):
        with pytest.raises(ValueError):
            turn_wire.read(bad, p)


def test_additive_global_minimum():
    rng = np.random.default_rng(11735)
    n = 21
    x = rng.normal(size=(n, 9))
    p = dict(first=rng.normal(size=(15, 9)), second=rng.normal(size=(7, 9)))
    i, j = beam(x, p, neural=False)
    y = p["first"][i] + p["second"][j]
    target = np.min(
        [np.square(x - a - b).sum(1) for a, b in itertools.product(p["first"], p["second"])], axis=0
    )
    np.testing.assert_allclose(np.square(x - y).sum(1), target)


@pytest.mark.parametrize("n,b", [(27, 12), (83, 13), (130, 16)])
def test_varied_ranks(n, b):
    rng = np.random.default_rng(440)
    d = 128
    p = dict(mu=np.zeros(d), basis=np.eye(d), coarse=rng.normal(size=(256, d)))
    p[f"second{b}"] = rng.normal(size=(1 << (b - 8), d))
    x = rng.normal(size=(n, d))
    cap = 32 + (n * b + 7) // 8
    for method in ("svd", "rvq"):
        w, c = turn_static.fit(x, p, {}, method, cap)
        y = turn_static.solve(w, p, {})
        assert len(w) == cap == c["header"] + c["body"] + c["padding"]
        assert y.shape == x.shape and np.isfinite(y).all()
        for bad in break_bytes(w):
            with pytest.raises(ValueError):
                turn_static.solve(bad, p, {})
