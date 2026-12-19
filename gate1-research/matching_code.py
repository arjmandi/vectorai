"""Fixed 32 KiB packet with public, source-independent head layout."""

import struct
import zlib

import numpy as np

HEADER = struct.Struct("<4sBBBB6I")
CAP = 32768
SLOTS = {16: 20, 8: 38}
MAGIC = b"VAM1"


def quant(x, bits):
    if bits == 16:
        h = x.astype("<f2")
        if not np.isfinite(h).all():
            raise ValueError("outside half range")
        return h.tobytes(), h.astype(float)
    scale = np.maximum(np.max(np.abs(x), -1) / 127, 2**-24).astype("<f2")
    if not np.isfinite(scale).all():
        raise ValueError("bad scale")
    q = np.clip(np.rint(x / scale[..., None]), -127, 127).astype("i1")
    return scale.tobytes() + q.tobytes(), q.astype(float) * scale[..., None]


def encode(k, b, v, bits, kind):
    n = SLOTS[bits]
    if (
        k.shape != v.shape
        or k.shape != (12, n, 32)
        or b.shape != (12, n)
        or kind not in ("omp", "rms")
    ):
        raise ValueError("bad layout")
    data = quant(k, bits)[0] + b.astype("<f2").tobytes() + quant(v, bits)[0]
    h = HEADER.pack(MAGIC, 1, bits, int(kind == "omp"), 0, 12, n, 32, len(data), 0, 0)[:-4]
    wire = h + struct.pack("<I", zlib.crc32(data, zlib.crc32(h))) + data
    if len(wire) > CAP:
        raise ValueError("too long")
    return wire.ljust(CAP, b"\0")


def decode(wire):
    if len(wire) != CAP:
        raise ValueError("wrong bytes")
    magic, version, bits, kind, zero, g, n, d, size, pad, crc = HEADER.unpack_from(wire)
    body = wire[32 : 32 + size]
    if (
        magic != MAGIC
        or version != 1
        or kind > 1
        or zero
        or pad
        or (g, d) != (12, 32)
        or n != SLOTS.get(bits)
        or size != g * n * (130 if bits == 16 else 70)
        or any(wire[32 + size :])
        or crc != zlib.crc32(body, zlib.crc32(wire[:28]))
    ):
        raise ValueError("bad layout")
    length = (size - g * n * 2) // 2

    def block(blob):
        if bits == 16:
            return np.frombuffer(blob, dtype="<f2").astype(float).reshape(g, n, d)
        scale = np.frombuffer(blob, dtype="<f2", count=g * n).astype(float).reshape(g, n, 1)
        if np.any(scale <= 0):
            raise ValueError("bad scale")
        return scale * np.frombuffer(blob, dtype="i1", offset=g * n * 2).reshape(g, n, d)

    key = block(body[:length])
    bias = np.frombuffer(body[length:-length], dtype="<f2").astype(float).reshape(g, n)
    value = block(body[-length:])
    if not all(np.isfinite(x).all() for x in (key, bias, value)):
        raise ValueError("invalid values")
    return key, bias, value


def weights(q, k, b):
    a = q @ k.swapaxes(-1, -2) / np.sqrt(32) + b[..., None, :]
    np.exp(a - a.max(axis=-1, keepdims=True), out=a)
    return a / a.sum(-1, keepdims=True)


def solve(wire, q):
    k, b, v = decode(wire)
    return (weights(q.transpose(1, 0, 2), k, b) @ v).transpose(1, 0, 2)
