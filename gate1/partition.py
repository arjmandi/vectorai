"""Static hidden-state source codes. Explicitly ineligible as DE records."""

import struct
import zlib

import numpy as np
from record import pack, packed_bytes, unpack

HEADER = struct.Struct("<4sBBHIIIIII")
BLOCK = 64
MAGIC = b"VQP1"


def span(n, k):
    if k < 2 or n < 0:
        raise ValueError("Invalid alphabet")
    return ((k**n - 1).bit_length() + 7) // 8


def cost(n, k):
    count, rest = divmod(n, BLOCK)
    return count * span(BLOCK, k) + span(rest, k)


def radix(ids, k):
    out = []
    for start in range(0, len(ids), BLOCK):
        part = ids[start : start + BLOCK]
        word = 0
        for symbol in part:
            if not 0 <= symbol < k:
                raise ValueError("Out-of-range symbol")
            word = word * k + int(symbol)
        out.append(word.to_bytes(span(len(part), k), "big"))
    return b"".join(out)


def symbols(raw, n, k):
    if len(raw) != cost(n, k):
        raise ValueError("Invalid code size")
    cursor = 0
    idx = np.empty(n, dtype=int)
    for start in range(0, n, BLOCK):
        count = min(n - start, BLOCK)
        size = span(count, k)
        word = int.from_bytes(raw[cursor : cursor + size], "big")
        cursor += size
        for j in range(start + count - 1, start - 1, -1):
            word, idx[j] = divmod(word, k)
        if word:
            raise ValueError("Out-of-range packed group")
    return idx


def create(task, n, dim, cap, k, body, *, mask=None, k2=0):
    variant = int(mask is not None)
    if variant:
        body = pack(mask.astype(int), 1) + body
    fields = (MAGIC, task, variant, dim, n, k, k2, 0, len(body))
    prefix = HEADER.pack(*fields, 0)[:-4]
    checksum = zlib.crc32(body, zlib.crc32(prefix))
    data = prefix + struct.pack("<I", checksum) + body
    if len(data) > cap:
        raise ValueError("Record exceeds cap")
    return data.ljust(cap, b"\0")


def solve(wire, q=None, **codebooks):
    if q is not None:
        raise ValueError("No query-dependent reconstruction")
    magic, t, variant, d, n, k, k2, pad, length, crc = HEADER.unpack_from(wire)
    end = HEADER.size + length
    body = wire[HEADER.size : end]
    if (
        magic != MAGIC
        or pad
        or any(wire[end:])
        or len(body) != length
        or zlib.crc32(body, zlib.crc32(wire[: HEADER.size - 4])) != crc
    ):
        raise ValueError("Invalid source code")
    if variant == 0:
        table = codebooks[f"task{t}_{k}"]
        if table.shape != (k, d):
            raise ValueError("Expected public table")
        return table[symbols(body, n, k)].astype(np.float64)[None]
    if variant != 1 or t != 5:
        raise ValueError("Unknown format option")
    m = packed_bytes(n, 1)
    mask = unpack(body[:m], n, 1).astype(bool)
    n1 = int(mask.sum())
    z = np.empty((n, d))
    split = m + cost(n1, k)
    z[mask] = codebooks["transfers"][symbols(body[m:split], n1, k)]
    z[~mask] = codebooks[f"others_{k2}"][symbols(body[split:], n - n1, k2)]
    return z[None]
