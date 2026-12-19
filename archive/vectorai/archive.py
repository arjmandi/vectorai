"""Finite progressive archives for one regularly sampled signed-integer channel."""

from dataclasses import dataclass
from io import BytesIO
from operator import index
from struct import Struct
from zlib import crc32

import numpy as np

from . import harmonic
from .packing import decode_layer, encode_layer

MISSING = -32768
MAGIC = b"VAI1"
HEADER = Struct("<4sHBH")  # magic, count, flags, base maximum error
LAYER = Struct("<HI")  # maximum error, payload size
CHECK = Struct("<I")
DEFAULT = (10, 1, 0)
MODELS = ("zero", "tide")


@dataclass(frozen=True)
class Read:
    samples: np.ndarray
    bound: int
    consumed: int
    model: str
    layers: int


def checked(values):
    x = np.asarray(values)
    if x.ndim != 1 or not 1 <= len(x) <= harmonic.MAX_N or x.dtype.kind not in "iu":
        raise ValueError(f"expected 1..{harmonic.MAX_N} integer samples")
    if x.min() < MISSING or x.max() > 32767:
        raise ValueError("input outside signed int16")
    return x.astype(np.int64)


def encode(values, *, model="tide", levels=DEFAULT):
    """Emit a single exact archive. Any nonnegative request can be satisfied."""
    x = checked(values)
    valid = x != MISSING
    levels = tuple(index(e) for e in levels)
    if (
        not levels
        or levels[-1] != 0
        or any(a <= b for a, b in zip((65535,) + levels[:-1], levels, strict=True))
    ):
        raise ValueError("levels must decrease strictly from <=65534 to zero")
    flags = MODELS.index(model)
    mask = b""
    if not valid.all():
        flags |= 2
        mask = np.packbits(valid, bitorder="little").tobytes()
    params = b""
    if model == "tide":
        params = harmonic.fit(x, valid)
        p = harmonic.predict(len(x), params)
    else:
        p = np.zeros_like(x)
    residual = (x - p)[valid]
    bound = int(abs(residual).max(initial=0))
    header = HEADER.pack(MAGIC, len(x), flags, bound) + mask + params
    checksum = crc32(header)
    out = bytearray(header + CHECK.pack(checksum))
    for e in levels:
        if e >= bound:
            continue
        step = 2 * e + 1
        q = (residual + e) // step
        body = encode_layer(q)
        residual -= step * q
        bound = int(abs(residual).max(initial=0))
        if bound > e:
            raise AssertionError("encoder failed error contract")
        # Store the nominal step via e. The residual is kept unclipped for later layers.
        block = LAYER.pack(e, len(body)) + body
        checksum = crc32(block, checksum)
        out.extend(block + CHECK.pack(checksum))
        # If a layer happened to be exact, the reader still needs a zero marker.
        # Subsequent refinement uses the nominal guarantee, not an empirical guess.
        bound = e
    return bytes(out)


def read(stream, tolerance=0):
    """Read exactly as far as required from an open binary stream."""
    tolerance = index(tolerance)
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    consumed = 0

    def take(n):
        nonlocal consumed
        block = stream.read(n)
        if len(block) != n:
            raise ValueError("archive truncated before requested tolerance")
        consumed += n
        return block

    head = take(HEADER.size)
    magic, n, flags, bound = HEADER.unpack(head)
    if magic != MAGIC or flags > 3 or not 1 <= n <= harmonic.MAX_N or bound > 65534:
        raise ValueError("invalid header")
    model = MODELS[flags & 1]
    mask = take((n + 7) // 8) if flags & 2 else b""
    params = take(harmonic.MODEL_BYTES) if model == "tide" else b""
    checksum = crc32(head + mask + params)
    if take(CHECK.size) != CHECK.pack(checksum):
        raise ValueError("header checksum mismatch")
    valid = (
        np.unpackbits(np.frombuffer(mask, dtype="u1"), bitorder="little", count=n).astype(bool)
        if mask
        else np.ones(n, bool)
    )
    count = int(valid.sum())
    p = harmonic.predict(n, params) if params else np.zeros(n, dtype=np.int64)
    layers = 0
    while bound > tolerance:
        head = take(LAYER.size)
        e, size = LAYER.unpack(head)
        if e >= bound or size > 4 * n + 3:
            raise ValueError("invalid layer")
        body = take(size)
        checksum = crc32(head + body, checksum)
        if take(CHECK.size) != CHECK.pack(checksum):
            raise ValueError("layer checksum mismatch")
        q = decode_layer(body, count)
        if (q > 65534).any() or (q < -65534).any():
            raise ValueError("invalid correction")
        p[valid] += q * (2 * e + 1)
        if np.any(np.abs(p) > 98301):
            raise ValueError("prediction out of range")
        layers += 1
        bound = e
    samples = np.where(valid, np.clip(p, -32767, 32767), MISSING).astype("<i2")
    return Read(samples, bound, consumed, model, layers)


def decode(blob, tolerance=0):
    return read(BytesIO(blob), tolerance)
