from dataclasses import replace

import numpy as np
import pytest

from src.bearings import weights
from src.compass import BITS, HEADER, Packet, Reader, Shared, unit
from src.shelves import LENGTH, SEAL, Envelope, blocks, merge, read


def material():
    rng = np.random.default_rng(108)
    shared = Shared(
        unit(rng.normal(size=(27, 16))).astype("<f2"),
        np.eye(16, dtype="<f4"),
        np.eye(16, dtype="<f4"),
    )
    ptr = np.arange(0, 2001, 50)
    ids = rng.integers(27, size=ptr[-1], dtype="u2")
    return shared, ids, ptr


def test_partition():
    ptr = np.array([0, 5, 7, 9, 13, 16, 24, 26])
    groups = list(blocks(ptr, span=9, limit=2))
    assert [(s[1].start, s[1].stop) for s in groups] == [
        (0, 7),
        (7, 13),
        (13, 16),
        (16, 24),
        (24, 26),
    ]
    for _, _, x in groups:
        assert x[0] == 0 and x[-1] <= 9
    for p in (np.array([1, 4]), np.array([0, 10]), np.array([0, 0])):
        with pytest.raises(ValueError):
            list(blocks(p, span=7))


@pytest.mark.parametrize("bits", BITS)
def test_metrics(bits):
    shared, ids, ptr = material()
    e = Envelope.make(shared, ids, ptr, span=570, limit=13)
    single = Envelope.make(shared, ids, ptr)
    assert e.widths[bits] == 16
    assert len(e.segments) == 4
    rng = np.random.default_rng(970)
    z = rng.normal(size=(40, 16))
    bias = rng.normal(size=40)
    lam = rng.uniform(0, 2, size=40)
    blobs = [plan.write("tilt", bits, z[sl], bias[sl], lam[sl]) for sl, _, _, plan in e.segments]
    packed = e.write(blobs)
    assert len(packed) == e.fixed + 40 * 16 * bits // 8 <= e.allowance
    assert e.fixed == SEAL.size + sum(
        LENGTH.size + HEADER + len(p.data) + 6 * p.n for *_, p in e.segments
    )
    side = read(packed, shared)
    direct = single.segments[0][-1].write("tilt", bits, z, bias, lam)
    original = Packet.read(direct, shared)
    codes_only = b"".join(
        blob[-plan.n * 16 * bits // 8 :] for blob, (*_, plan) in zip(blobs, e.segments, strict=True)
    )
    assert codes_only == direct[-40 * 16 * bits // 8 :]
    # The inverse DCT uses a different final SIMD lane in odd-sized blocks.
    np.testing.assert_allclose(side.coef, original.coef, rtol=0, atol=2e-15)
    for k in ("df", "ptr", "ids", "bias", "lam"):
        np.testing.assert_array_equal(getattr(side, k), getattr(original, k))
    query = rng.normal(size=(11, 16))
    codes = rng.integers(27, size=11, dtype="u2")
    starts = np.array([0, 4, 11])
    np.testing.assert_array_equal(side.idf(codes), weights(ids, ptr, codes))
    np.testing.assert_allclose(
        Reader(shared, side).score(query, codes, starts),
        Reader(shared, original).score(query, codes, starts),
        rtol=0,
        atol=5e-15,
    )
    for raw in (packed[:-1], bytes([0]) + packed[1:], packed + b"a", b""):
        with pytest.raises(ValueError):
            read(raw, shared)
    with pytest.raises(ValueError):
        e.write(blobs[:-1])
    with pytest.raises(ValueError):
        merge([side, replace(original, mode="max")])
    with pytest.raises(ValueError):
        merge([])
    with pytest.raises(ValueError):
        e.write([b""] * len(blobs))
    with pytest.raises(ValueError):
        replace(e, count=1).write(blobs)
    with pytest.raises(ValueError):
        _ = replace(e, count=1).widths
