"""Static progressive quantization. No access to this codebook from an equation."""

import struct
import zlib

import numpy as np

from .packet import BASE, HEADER

MAGIC = b"VAT1"
LEVELS = 8
SIZES = 1 << np.arange(LEVELS + 1)


def split_counts(n, bits):
    return np.diff(np.arange(n + 1, dtype=np.int64) * bits // n)


def schedule(n, size):
    cut = size // 2
    first = split_counts(n, 8 * cut)
    allbits = split_counts(n, 8 * size)
    # A shorter sequence of even allocations could assign more to some symbols
    # when only one bit is available. Clamp and move the excess to eligible rows.
    first = np.minimum(first, allbits)
    extra = 8 * cut - int(first.sum())
    if extra:
        first[np.flatnonzero(first < allbits)[:extra]] += 1
    if first.sum() != 8 * cut or (first > allbits).any() or allbits.max() > LEVELS:
        raise ValueError("Invalid tree budget")
    return first, allbits


def write(h, cap, version, profile, table):
    n = len(h)
    size = min(cap - HEADER.size, n * LEVELS // 8)
    if n < 1 or size < 2 or version not in (0, 1) or not 0 <= profile < 10:
        raise ValueError("Invalid static packet")
    first, depth = schedule(n, size)
    ids = np.zeros(n, dtype=int)
    for k in np.unique(depth):
        sites = np.flatnonzero(depth == k)
        centers = table[2**k : 2 ** (k + 1)].astype(float)
        distances = np.sum(centers**2, axis=1) - 2 * h[sites] @ centers.T
        ids[sites] = distances.argmin(axis=1)
    j = np.arange(LEVELS)[None, :]
    active = j < depth[:, None]
    bits = (ids[:, None] >> np.maximum(0, depth[:, None] - 1 - j)) & 1
    delivered = j < first[:, None]
    seq = np.r_[bits[delivered], bits[active & ~delivered]]
    data = np.packbits(seq.astype(np.uint8), bitorder="little").tobytes()
    cut = len(data) // 2
    fields = (MAGIC, 1, version, 0, profile, n, size, cut, 0)
    head = HEADER.pack(*fields, 0, 0)[:-8]
    a = zlib.crc32(data[:cut], zlib.crc32(head))
    b = zlib.crc32(data[cut:], a)
    return head + struct.pack("<I", a) + data[:cut] + struct.pack("<I", b) + data[cut:]


def read(wire, table):
    if len(wire) < BASE.size:
        raise ValueError("Missing header")
    magic, fmt, version, flag, profile, n, size, cut, reserved, checksum = BASE.unpack_from(wire)
    end = BASE.size + cut
    if (
        magic != MAGIC
        or fmt != 1
        or version > 1
        or flag
        or profile >= 10
        or reserved
        or not 0 < n <= 2**22
        or not 2 <= size <= n
        or cut != size // 2
        or len(wire) not in (end, size + HEADER.size)
    ):
        raise ValueError("Invalid tree header")
    data = wire[BASE.size : end]
    if zlib.crc32(data, zlib.crc32(wire[: BASE.size - 4])) != checksum:
        raise ValueError("Invalid tree prefix")
    first, depth = schedule(n, size)
    j = np.arange(LEVELS)[None, :]
    bits = np.zeros((n, LEVELS), dtype=int)
    delivered = j < first[:, None]
    bits[delivered] = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")

    def values(k):
        index = (1 << k) + (bits << np.maximum(0, k[:, None] - 1 - j)).sum(axis=1)
        return table[index].astype(float)

    prefix = values(first)
    if len(wire) == end:
        return prefix, prefix
    extra = wire[end + 4 :]
    if zlib.crc32(extra, checksum) != struct.unpack_from("<I", wire, end)[0]:
        raise ValueError("Invalid tree suffix")
    bits[(j < depth[:, None]) & ~delivered] = np.unpackbits(
        np.frombuffer(extra, dtype=np.uint8), bitorder="little"
    )
    return prefix, values(depth)


def prefix(wire):
    return wire[: BASE.size + BASE.unpack_from(wire)[7]]
