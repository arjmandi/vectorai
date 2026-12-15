import zlib

import numpy as np
import pytest

from src.vertex_bits import (
    STEP,
    Source,
    bits_read,
    bits_write,
    distribute,
    grid_read,
    grid_write,
    open_seal,
    pack_edges,
    seal,
    spherical_read,
    spherical_write,
    unpack_edges,
)
from src.vertex_data import D


@pytest.mark.parametrize("bits", range(1, 9))
def test_codes(bits):
    rng = np.random.default_rng(413)
    x = rng.integers(0, 1 << bits, (190, D), dtype="u1")
    b = bits_write(x, bits)
    assert len(b) == len(x) * STEP * bits
    np.testing.assert_array_equal(x, bits_read(b, bits))


def test_varying_rates():
    rng = np.random.default_rng(27)
    n = 301
    x = rng.normal(0, 0.1, (n, D)).astype("f")
    x[0] = 0
    for units in (0, 1, n, 5 * n + 77, n * 8, n * 8 + 9):
        bits = distribute(np.linalg.norm(x, axis=1), units)
        assert bits.sum() == min(units, n * 8)
        block, v = grid_write(x, bits)
        assert len(block) == 2 * n + STEP * int(bits.sum())
        r = Source(block)
        back = grid_read(r, n, bits)
        r.finish()
        np.testing.assert_array_equal(back, v)
        assert not back[0].any()
        assert np.linalg.norm(x - back) <= np.linalg.norm(x) + 1e-6
    np.testing.assert_array_equal(distribute(np.zeros(4), 11), [8, 3, 0, 0])


@pytest.mark.parametrize("bits", [0, 1, 2, 4, 8])
def test_projection(bits):
    rng = np.random.default_rng(222)
    e = rng.standard_normal(D).astype("f")
    e /= np.linalg.norm(e)
    x = rng.normal(0, 0.05, (64, D)).astype("f")
    start = rng.normal(0, 0.05, x.shape).astype("f")
    rec, y = spherical_write(x, start, e, bits, e, 0.5)
    assert len(rec) == len(x) * (4 + STEP * bits)
    reader = Source(rec)
    np.testing.assert_array_equal(y, spherical_read(reader, start, e, bits))
    reader.finish()
    normal = e + 0.5 * x
    assert np.max(np.abs(np.sum((x - y) * normal, axis=1))) < 0.00015


def test_edges():
    g = np.array([0, 0, 2, 2, 3, 4], "i")
    v = np.array([0, 1, 0, 60000, 0, 9], "i")
    raw = pack_edges(9, 60001, g, v)
    ga, va = unpack_edges(raw, 9, 60001, len(g))
    np.testing.assert_array_equal(ga, g)
    np.testing.assert_array_equal(va, v)
    for rec in (b"", raw[:-1], raw + b"x", b"\5" + raw[1:], b"\0" + zlib.compress(bytes(100000))):
        with pytest.raises(ValueError):
            unpack_edges(rec, 9, 60001, len(g))
    with pytest.raises(ValueError):
        pack_edges(9, 60001, g, np.array([1, 1, 2, 3, 4, 5]))
    with pytest.raises(ValueError):
        pack_edges(9, 60000, g, v)


def test_seal_and_input_validation():
    raw = seal(b"hello")
    r = open_seal(raw)
    assert r.take(3) == b"hel"
    with pytest.raises(ValueError):
        r.finish()
    assert r.take(2) == b"lo"
    r.finish()
    for rec in (raw[:-1], raw[1:], b"F" + raw[1:]):
        with pytest.raises(ValueError):
            open_seal(rec)
    for n in (1, -3):
        with pytest.raises(ValueError):
            r.take(n)
    with pytest.raises(ValueError):
        distribute(np.ones(2), -1)
    with pytest.raises(ValueError):
        grid_read(Source(b"\0" * 100), 1, 9)
    with pytest.raises(ValueError):
        grid_write(np.full((4, D), np.nan), 3)
