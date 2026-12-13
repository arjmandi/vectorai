from io import BytesIO

import numpy as np
import pytest

from vectorai import MISSING, decode, encode, harmonic, packing, read
from vectorai.bytefield import map_bytes, unmap_bytes


@pytest.mark.parametrize("model", ["zero", "tide"])
@pytest.mark.parametrize("n", [1, 2, 7, 128, 1001, 8760])
def test_read_requests(n, model):
    rng = np.random.default_rng(n)
    x = rng.integers(-32768, 32768, n, dtype=np.int16)
    x[::17] = MISSING
    if n > 2:
        x[1:3] = [-32767, 32767]
    blob = encode(x, model=model, levels=[3183, 127, 11, 3, 1, 0])
    last = 0
    last_err = 65535
    for target in [99999, 65534, 3184, 3183, 129, 12, 11, 10, 3, 2, 1, 0]:
        f = BytesIO(blob)
        y = read(f, target)
        assert f.tell() == y.consumed >= last
        assert np.array_equal(x == MISSING, y.samples == MISSING)
        err = int(np.abs(y.samples.astype(int) - x).max())
        assert err <= last_err
        assert err <= y.bound <= target
        assert np.array_equal(decode(blob[: y.consumed], target).samples, y.samples)
        last, last_err = y.consumed, err
    assert y.samples.tobytes() == x.astype("<i2").tobytes()
    assert y.consumed == len(blob)


def test_every_prefix_integrity():
    x = np.arange(100, 300, dtype=np.int16)
    blob = encode(x, model="zero")
    for pos in range(len(blob)):
        corrupt = bytearray(blob)
        corrupt[pos] ^= 16
        with pytest.raises(ValueError):
            decode(corrupt)
        with pytest.raises(ValueError):
            decode(blob[:pos])
    y = decode(blob, 10)
    with pytest.raises(ValueError):
        decode(blob[: y.consumed], 1)
    assert decode(blob[: y.consumed] + b"bad suffix", 10).consumed == y.consumed


@pytest.mark.parametrize(
    "x", [[], [[12]], [-50000], [32768], [0.2], [None], np.zeros(harmonic.MAX_N + 1, dtype=int)]
)
def test_bad_input(x):
    with pytest.raises(ValueError):
        encode(x)


@pytest.mark.parametrize("levels", [[10, 1], [1, 1, 0], [1, 3, 0], [-1, 0], [], [70000, 0]])
def test_bad_precision(levels):
    with pytest.raises(ValueError):
        encode([0], levels=levels)


def test_special():
    assert decode(encode([MISSING] * 11)).bound == 0
    assert decode(encode([0] * 100, model="zero")).layers == 0
    with pytest.raises(ValueError):
        decode(b"", -1)
    with pytest.raises(TypeError):
        decode(b"", 0.1)
    with pytest.raises(ValueError):
        encode([2], model="unknown")


@pytest.mark.parametrize("peak", [0, 1, 2, 3, 6, 9, 24, 127, 128, 2011, 65535, 262136])
def test_packing(peak):
    v = np.random.default_rng(42).integers(-peak, peak + 1, 5000)
    blob = packing.pack(v)
    assert np.array_equal(v, packing.unpack(blob, len(v)))
    for candidate in packing.entropy_options(v):
        assert np.array_equal(v, packing.unpack(candidate, len(v)))
    for k in (0, 1, 2, 12, 24, 25):
        assert np.array_equal(v, packing.restore(packing.difference(v, k), k))


@pytest.mark.parametrize("k", packing.ORDERS)
def test_autoregressive(k):
    q = np.round(900 * np.sin(np.arange(600) * 0.156)).astype(np.int64)
    assert np.array_equal(q, packing.decode_layer(packing.encode_ar(q, k), len(q)))


@pytest.mark.parametrize("data", [b"", b"hello", bytes(range(256)) * 20, bytes([255, 0, 254, 1])])
def test_byte_field(data):
    assert unmap_bytes(map_bytes(data)) == data


def test_random_schedules():
    from vectorai.harmonic import MAX_N

    rng = np.random.default_rng(42)
    for i in range(120):
        n = int(rng.integers(1, 1800)) if i < 119 else MAX_N
        x = rng.integers(-32768, 32768, n, dtype=np.int16)
        if i % 4 == 0:
            x[:] = x[0]
        elif i % 4 == 1:
            x = np.int16(np.sin(np.arange(n) * 0.51) * 32000)
        elif i % 4 == 2:
            x = rng.integers(-23, 23, n, dtype=np.int16)
        if i % 3:
            x[rng.uniform(size=n) < 0.24] = -32768
        levels = sorted(set(rng.integers(1, 65535, 3).tolist() + [10000, 100, 2, 0]), reverse=True)
        b = encode(x, model="tide" if i % 2 else "zero", levels=levels)
        for e in [30000, 8000, 400, 3, 1, 0]:
            p = decode(b, e)
            assert np.array_equal(x == -32768, p.samples == -32768)
            assert abs(p.samples.astype(int) - x).max() <= p.bound <= e
        assert len(b) == p.consumed
