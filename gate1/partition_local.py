"""Self-contained static transfer code. No public dictionary."""

import struct
import zlib

import numpy as np
from partition import cost, symbols
from record import packed_bytes, qsize, unpack

HEADER = struct.Struct("<4sBBHIIIIII")
MAGIC = b"VQT1"


def size(k, d, bits):
    return 2 * k * d if bits == 16 else qsize(k, d, bits)


def table(body, k, d, bits):
    if bits == 16:
        return np.frombuffer(body, "<f2").reshape(k, d).astype(float)
    if bits not in (4, 8):
        raise ValueError("Invalid precision")
    scale = np.frombuffer(body[: 2 * k], "<f2").astype(float)[:, None]
    codes = unpack(body[2 * k :], k * d, bits).astype(float).reshape(k, d)
    return (codes - ((1 << (bits - 1)) - 1)) * scale


def solve(wire, q=None):
    if q is not None:
        raise ValueError("No external coordinates for this code")
    magic, b1, b2, d, n, k, k2, task, length, crc = HEADER.unpack_from(wire)
    end = HEADER.size + length
    body = wire[HEADER.size : end]
    if (
        magic != MAGIC
        or task != 5
        or len(body) != length
        or any(wire[end:])
        or zlib.crc32(body, zlib.crc32(wire[: HEADER.size - 4])) != crc
    ):
        raise ValueError("Invalid local record")
    a = packed_bytes(n, 1)
    mask = unpack(body[:a], n, 1).astype(bool)
    count = int(mask.sum())
    b = a + size(k, d, b1)
    c = b + size(k2, d, b2)
    f = c + cost(count, k)
    z = np.empty((n, d))
    z[mask] = table(body[a:b], k, d, b1)[symbols(body[c:f], count, k)]
    z[~mask] = table(body[b:c], k2, d, b2)[symbols(body[f:], n - count, k2)]
    return z[None]
