"""Deployment from a full record, public centroids, projection and a shared context law."""

import struct
import zlib

import numpy as np
from context_code import METHODS, predict

HEADER = struct.Struct("<4sBBBB6I")
MAGIC = b"VNF1"
BASE = 1 << 23
BITS = 16
TOTAL = 1 << BITS


def pack(ids, frequency):
    start = np.r_[0, np.cumsum(frequency)]
    if start[-1] != TOTAL or (frequency < 1).any():
        raise ValueError("bad frequency")
    result = bytearray()
    state = BASE
    for i in ids[::-1]:
        count = int(frequency[i])
        while state >= ((BASE >> BITS) << 8) * count:
            result.append(state & 255)
            state >>= 8
        state = ((state // count) << BITS) + state % count + int(start[i])
    return struct.pack("<I", state) + bytes(result[::-1])


def unpack(blob, n, frequency):
    if len(blob) < 4 or frequency.sum() != TOTAL or (frequency < 1).any():
        raise ValueError("bad prior")
    table = np.repeat(np.arange(len(frequency)), frequency)
    start = np.r_[0, np.cumsum(frequency)]
    (state,) = struct.unpack_from("<I", blob)
    ids = np.empty(n, int)
    j = 4
    for t in range(n):
        low = state & (TOTAL - 1)
        i = table[low]
        ids[t] = i
        state = (state >> BITS) * int(frequency[i]) + low - int(start[i])
        while state < BASE:
            if j >= len(blob):
                raise ValueError("early termination")
            state = (state << 8) + blob[j]
            j += 1
    if state != BASE or j != len(blob):
        raise ValueError("invalid ending")
    return ids


def encode(ids, frequency, profile, method, cap):
    blob = pack(ids, frequency)
    head = HEADER.pack(
        MAGIC, 1, profile, METHODS.index(method), 0, len(ids), len(frequency), len(blob), 0, 0, 0
    )[:-4]
    wire = head + struct.pack("<I", zlib.crc32(blob, zlib.crc32(head))) + blob
    if len(wire) > cap:
        raise ValueError("too large")
    return wire.ljust(cap, b"\0")


def read(wire, prior):
    if len(wire) < 32:
        raise ValueError("bad header")
    magic, version, profile, m, res, n, k, size, a, b, check = HEADER.unpack_from(wire)
    blob = wire[32 : 32 + size]
    if (
        magic != MAGIC
        or version != 1
        or res
        or a
        or b
        or profile >= 3
        or m >= len(METHODS)
        or list(prior["tag"]) != [profile, m, k]
        or not 1 <= n <= 1000000
        or prior["centers"].shape != (k, 384)
        or len(blob) != size
        or any(wire[32 + size :])
        or check != zlib.crc32(blob, zlib.crc32(wire[:28]))
    ):
        raise ValueError("bad packet")
    ids = unpack(blob, n, prior["frequency"])
    return ids, METHODS[m]


def solve(wire, prior, frame, steps=4, disable=""):
    ids, m = read(wire, prior)
    x = prior["centers"][ids].astype(float)
    if m == "identity":
        return x
    z = (x - frame["origin"]) @ frame["basis"] / frame["scale"]
    y = predict(z, prior, m, steps=steps, disable=disable)
    return x + ((y - z) * frame["scale"]) @ frame["basis"].T
