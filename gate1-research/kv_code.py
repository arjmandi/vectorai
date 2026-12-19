"""Grouped asymmetric affine 2-bit quantization. Public head size 32, 12 heads."""

import struct
import zlib

import numpy as np

from record import pack, unpack

HEADER = struct.Struct("<4sBBBB6I")
MAGIC = b"VKQ1"
KINDS = ("midpoint", "bins", "clustered")


def quant(x):
    groups = x.reshape(-1, 32)
    lo = groups.min(1).astype("<f2")
    scale = np.maximum((groups.max(1) - lo.astype(float)) / 3, 2**-24).astype("<f2")
    code = np.clip(np.rint((groups - lo[:, None]) / scale[:, None]), 0, 3).astype(int)
    return lo.tobytes() + scale.tobytes() + pack(code.ravel(), 2)


def restore(blob, n):
    if len(blob) != 12 * n:
        raise ValueError("bad group length")
    low, step = np.frombuffer(blob[: 4 * n], "<f2").astype(float).reshape(2, n)
    if not np.all(np.isfinite(low) & np.isfinite(step) & (step > 0)):
        raise ValueError("bad affine range")
    return low[:, None] + step[:, None] * unpack(blob[4 * n :], 32 * n, 2).reshape(n, 32)


def encode(key, value, counts, mode, cap):
    # First axis is head. Key groups span positions, value groups span one head vector.
    h, n, d = key.shape
    if h != 12 or d != 32 or n % 32 or key.shape != value.shape:
        raise ValueError("wrong axes")
    mass = b"" if counts is None else counts.astype("<u4").tobytes()
    body = quant(key.transpose(0, 2, 1)) + quant(value) + mass
    head = HEADER.pack(MAGIC, 1, KINDS.index(mode), 2, 32, n, h, d, len(mass), len(body), 0)[:-4]
    wire = head + struct.pack("<I", zlib.crc32(body, zlib.crc32(head))) + body
    if len(wire) > cap:
        raise ValueError("too large")
    return wire.ljust(cap, b"\0")


def solve(wire, q):
    if len(wire) < 32:
        raise ValueError("short header")
    magic, v, kind, bits, g, n, h, d, m, size_bytes, crc = HEADER.unpack_from(wire)
    body = wire[32 : 32 + size_bytes]
    if (
        magic != MAGIC
        or v != 1
        or kind >= len(KINDS)
        or bits != 2
        or g != 32
        or h != 12
        or d != 32
        or not 1 <= n <= 65535
        or n % 32
        or m != (0 if kind == 0 else n * h * 4)
        or size_bytes != 24 * n * h + m
        or len(body) != size_bytes
        or any(wire[32 + size_bytes :])
        or crc != zlib.crc32(body, zlib.crc32(wire[:28]))
    ):
        raise ValueError("invalid KV control")
    size = 12 * n * h
    k = restore(body[:size], n * h).reshape(h, d, n)
    v = restore(body[size : 2 * size], n * h).reshape(h, n, d)
    logits = (q.transpose(1, 0, 2) @ k) / np.sqrt(d)
    if m:
        mass = np.frombuffer(body[2 * size :], "<u4").reshape(h, n)
        if not (mass > 0).all():
            raise ValueError("empty cluster")
        logits += np.log(mass)[:, None, :]
    prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return ((prob @ v) / prob.sum(2, keepdims=True)).transpose(1, 0, 2)
