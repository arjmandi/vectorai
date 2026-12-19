"""Case-sensitive wire with paid single-site and pairwise embedding measurements."""

import struct
import zlib

import numpy as np
from qa_rate import decode_regions, encode_regions, schedule
from qa_wire import HEADER, MAX_SIGNS, REGION_BITS, SIZE

MAGIC = b"VSP1"
METHODS = ("row", "once", "twice", "bp", "damped", "field", "euler", "map", "mean", "mf", "rk")
PROFILES = ("active", "broad", "uniform")
SLOPES = (3.0, 6.0, 12.0, 24.0)
REPEAT = (0, 1, 2, 3, 4)
LIMIT = 2048


def hops(n):
    if n < 5:
        raise ValueError("At least five sites required")
    return (1, min(137, (n - 1) // 2))


def relations(scores, r):
    """Two deterministic offsets. Two projections contribute per bit and per end."""
    out = []
    for j, k in enumerate(hops(len(scores))):
        i = 16 * j + np.arange(r)
        a = scores[..., i] - scores[..., i + 4]
        b = scores[..., i + 8] + scores[..., i + 12]
        out.append((a + np.roll(b, -k, axis=0)) * 0.5)
    return np.stack(out, axis=1)


def pack(g, x, p, cap, r=0, mode="row", profile="active", slope=6.0, soft=False):
    n = len(g)
    if not 5 <= n <= LIMIT or not 32 <= cap <= 65535 or r not in REPEAT:
        raise ValueError("Bad record dimensions or edge count")
    if np.any((g < 0) | (g >= SIZE)) or x.shape != (n, MAX_SIGNS) or not np.isfinite(x).all():
        raise ValueError("Bad measurements")
    group = encode_regions(g, p["count"])
    raw = len(group) * 8 >= n * REGION_BITS
    if raw:
        y = (g[:, None] >> np.arange(REGION_BITS)) & 1
        group = np.packbits(y.astype("u1"), bitorder="little").tobytes()
    edge = relations(x, r).ravel() >= 0
    count = min(n * MAX_SIGNS, 8 * (cap - 32 - len(group)) - len(edge))
    if count < 0:
        raise ValueError("Insufficient bytes")
    b, bits = schedule(profile, g, p, count, positive=x >= 0)
    body = group + np.packbits(np.r_[bits, edge].astype("u1"), bitorder="little").tobytes()
    flags = int(raw) + 2 * int(soft) + 4 * SLOPES.index(slope)
    meta = HEADER.pack(
        MAGIC,
        1,
        METHODS.index(mode),
        PROFILES.index(profile),
        r,
        n,
        cap,
        len(body),
        flags,
        len(group),
        count,
        len(edge),
        0,
    )[:-4]
    check = zlib.crc32(body, zlib.crc32(meta))
    wire = (meta + struct.pack("<I", check) + body).ljust(cap, b"\0")
    count_by_site = (b != 0).sum(1)
    cost = dict(
        header=32,
        regions=len(group),
        raw=int(raw),
        unary=int(count),
        pair=len(edge),
        rounding=(-(count + len(edge))) % 8,
        padding=cap - 32 - len(body),
        minimum=int(count_by_site.min()),
        maximum=int(count_by_site.max()),
    )
    assert (
        8 * (cost["header"] + cost["regions"] + cost["padding"])
        + cost["unary"]
        + cost["pair"]
        + cost["rounding"]
        == 8 * len(wire)
        == 8 * cap
    )
    return wire, cost


def unpack(wire, p):
    if len(wire) < 32:
        raise ValueError("Truncated header")
    magic, v, m, f, r, n, cap, z, flags, k, count, total, check = HEADER.unpack_from(wire)
    body = wire[32 : 32 + z]
    if (
        magic != MAGIC
        or v != 1
        or m >= len(METHODS)
        or f >= len(PROFILES)
        or r not in REPEAT
        or not 5 <= n <= LIMIT
        or cap != len(wire)
        or flags >= 4 * len(SLOPES)
        or not 0 < k <= z
        or total != 2 * n * r
        or count != min(n * MAX_SIGNS, 8 * (cap - 32 - k) - total)
        or z != k + (count + total + 7) // 8
        or len(body) != z
        or any(wire[32 + z :])
        or check != zlib.crc32(body, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Invalid case-sensitive packet")
    if flags & 1:
        row = np.unpackbits(np.frombuffer(body[:k], "u1"), bitorder="little")
        used = n * REGION_BITS
        if k != (used + 7) // 8 or row[used:].any():
            raise ValueError("Invalid group bits")
        g = row[:used].reshape(n, -1) @ (1 << np.arange(REGION_BITS))
    else:
        g = decode_regions(body[:k], n, p["count"])
    bits = np.unpackbits(np.frombuffer(body[k:], "u1"), bitorder="little")
    if bits[count + total :].any():
        raise ValueError("Invalid fill bits")
    s, _ = schedule(PROFILES[f], g, p, count, bits=bits[:count])
    edges = (2 * bits[count : count + total].astype("i1") - 1).reshape(n, 2, r)
    return dict(
        g=g,
        signs=s,
        edges=edges,
        method=METHODS[m],
        profile=PROFILES[f],
        slope=SLOPES[flags // 4],
        soft=bool(flags & 2),
    )


def tag(wire, mode, slope, soft):
    """Change three paid choices while preserving the original integrity check."""
    parts = list(HEADER.unpack_from(wire))
    body = wire[32 : 32 + parts[7]]
    if (
        parts[0] != MAGIC
        or len(wire) != parts[6]
        or parts[-1] != zlib.crc32(body, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Damaged input")
    parts[2] = METHODS.index(mode)
    parts[8] = (parts[8] & 1) + 2 * int(soft) + 4 * SLOPES.index(slope)
    h = HEADER.pack(*parts)[:-4]
    return h + struct.pack("<I", zlib.crc32(body, zlib.crc32(h))) + wire[32:]
