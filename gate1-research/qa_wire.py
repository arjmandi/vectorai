"""One record per passage. A paid vector region plus measured half-spaces."""

import struct
import zlib

import numpy as np
from qa_head import inverse, norm

HEADER = struct.Struct("<4sBBBBHHHHIIII")
MAGIC = b"VQR1"
REGION_BITS = 10
SIZE = 1 << REGION_BITS
MAX_SIGNS = 48
WIDTH = 29
CAP = 2048
METHODS = ("local", "one", "half", "repeat", "depth", "ode", "prior", "unigram")
LIMIT = 1024
EPS = 1e-8


def counts(n, cap):
    if n <= 0 or n > LIMIT or cap < 32:
        raise ValueError("Invalid passage dimensions")
    bits = (cap - HEADER.size) * 8 - REGION_BITS * n
    if bits < 0:
        raise ValueError("Insufficient budget for vector regions")
    k, r = divmod(bits, n)
    return np.minimum(MAX_SIGNS, k + (np.arange(n) < r)).astype(int)


def mode_header(n, m, p, cap, body, total):
    return HEADER.pack(
        MAGIC, 1, METHODS.index(m), p, REGION_BITS, n, cap, len(body), 0, total, 0, 0, 0
    )[:-4]


def serialize(regions, positive, m, profile, cap=CAP):
    n = len(regions)
    budget = counts(n, cap)
    keep = np.arange(MAX_SIGNS) < budget[:, None]
    if np.any((regions < 0) | (regions >= SIZE)) or positive.shape != (n, MAX_SIGNS):
        raise ValueError("Invalid measurements")
    group_bits = (regions[:, None] >> np.arange(REGION_BITS)) & 1
    bits = np.r_[group_bits.ravel(), positive[keep]].astype("u1")
    body = np.packbits(bits, bitorder="little").tobytes()
    h = mode_header(n, m, profile, cap, body, len(bits))
    crc = zlib.crc32(body, zlib.crc32(h))
    blob = (h + struct.pack("<I", crc) + body).ljust(cap, b"\0")
    assert len(blob) == cap
    return blob, dict(
        header=len(h) + 4,
        regions=n * REGION_BITS,
        signs=int(budget.sum()),
        rounding=len(body) * 8 - len(bits),
        padding=cap - 32 - len(body),
    )


def parse(packet):
    if len(packet) < 32:
        raise ValueError("Truncated header")
    magic, v, m, p, bits, n, cap, size, w, total, t, z, crc = HEADER.unpack_from(packet)
    if (
        magic != MAGIC
        or v != 1
        or m >= len(METHODS)
        or p >= 4
        or bits != REGION_BITS
        or len(packet) != cap
        or w
        or t
        or z
    ):
        raise ValueError("Malformed header")
    length = counts(n, cap)
    data = packet[32 : 32 + size]
    if (
        total != n * REGION_BITS + int(length.sum())
        or size != (total + 7) // 8
        or len(data) != size
        or any(packet[32 + size :])
        or zlib.crc32(data, zlib.crc32(packet[:28])) != crc
    ):
        raise ValueError("Corrupt body")
    raw = np.unpackbits(np.frombuffer(data, "u1"), bitorder="little")
    if raw[total:].any():
        raise ValueError("Nonzero fill bits")
    groups = raw[: n * REGION_BITS].reshape(n, -1) @ (1 << np.arange(REGION_BITS))
    signs = np.zeros((n, MAX_SIGNS), "f4")
    signs[np.arange(MAX_SIGNS) < length[:, None]] = (
        raw[n * REGION_BITS : total].astype("f4") * 2 - 1
    )
    return METHODS[m], p, groups, signs


def relabel(packet, name):
    _, p, g, s = parse(packet)
    return serialize(g, s > 0, name, p, len(packet))[0]


def vote(x, p):
    # A soft vote for a region containing 28 or 29 prototypes. No top label is emitted.
    dictionary = p["vectors"].reshape(-1, x.shape[1])
    out = []
    for i in range(0, len(x), 192):
        score = (x[i : i + 192] @ dictionary.T).reshape(-1, SIZE, WIDTH)
        prob = np.exp(24 * (score - score.max(axis=(1, 2), keepdims=True)))
        out.append((prob * p["valid"]).sum(-1).argmax(1))
    return np.concatenate(out)


def measure(v, groups, p):
    # Perform explicit projections, without taking any per-token class argmax.
    rows = np.einsum("nd,nkd->nk", v, p["vectors"][groups])
    return np.einsum("nk,nkb->nb", rows, p["directions"][groups])


def observe(h, p):
    return norm(inverse(h, p) - p["center"])


def write(h, p, method="local", profile=0, cap=CAP):
    x = observe(h, p)
    groups = vote(x, p)
    measurements = measure(x, groups, p)
    return serialize(groups, measurements >= 0, method, profile, cap)
