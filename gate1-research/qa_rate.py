"""Adaptive measurement allocation. The order follows the paid observations exactly."""

import struct
import zlib

import numpy as np
from qa_wire import CAP, HEADER, LIMIT, MAX_SIGNS, REGION_BITS, SIZE, measure, observe, vote

MAGIC = b"VAQ1"
METHODS = (
    "local",
    "once",
    "fixed",
    "depth",
    "ode",
    "one",
    "prior",
    "stack",
    "net",
    "deep",
    "tied",
    "field",
    "iter16",
)
METHODS += tuple(m + "_hard" for m in METHODS)
PROFILES = ("uniform", "active", "broad")
SCALE = 65536
L = 1 << 23
UNIT = 16384
BINARY = 256


def policies(p):
    valid = p["valid"]
    hist = np.rint(np.exp(p["prior"].astype(float)) - 0.5).astype("i8")
    n = np.sum((hist + 1) * valid, axis=1)
    count = 1 + np.diff(np.r_[0, np.cumsum(n) * (SCALE - SIZE) // n.sum()])
    # Integer logit tables are part of the shared protocol. Quantize once.
    odds = 1 / (1 + np.exp(-3.0 * p["expected"].astype(float)))
    prop = np.clip(np.rint(odds * BINARY), 1, BINARY - 1).astype("i2")
    return dict(count=count, prop=prop, hist=hist)


def encode_regions(groups, count):
    starts = np.r_[0, np.cumsum(count)]
    out = bytearray()
    state = L
    for g in groups[::-1]:
        f = int(count[g])
        while state >= ((L // SCALE) << 8) * f:
            out.append(state & 255)
            state >>= 8
        state = (state // f) * SCALE + state % f + int(starts[g])
    return struct.pack("<I", state) + bytes(out[::-1])


def decode_regions(blob, n, count):
    if len(blob) < 4 or np.any(count <= 0) or count.sum() != SCALE:
        raise ValueError("Invalid entropy stream or public frequencies")
    starts = np.r_[0, np.cumsum(count)]
    table = np.repeat(np.arange(len(count)), count)
    ids = np.empty(n, int)
    state = struct.unpack_from("<I", blob)[0]
    offset = 4
    for i in range(n):
        low = state % SCALE
        k = table[low]
        ids[i] = k
        state = (state // SCALE) * int(count[k]) + low - int(starts[k])
        while state < L:
            if offset >= len(blob):
                raise ValueError("Short region stream")
            state = (state << 8) + blob[offset]
            offset += 1
    if offset != len(blob) or state != L:
        raise ValueError("Unused region bits")
    return ids


def apportion(w, valid):
    available = UNIT - valid.sum(1)
    total = w.sum(1, keepdims=True)
    by_row = np.cumsum(w, axis=1) * available[:, None] // total
    return np.diff(by_row, axis=1, prepend=0) + valid


def schedule(profile, g, p, count, *, positive=None, bits=None):
    """Encoder and reader traverse identical integer states, asking one question per selected row."""
    if (positive is None) == (bits is None):
        raise ValueError("Supply the projections at write time or the bitstream at read time")
    n = len(g)
    if not 0 <= count <= n * MAX_SIGNS:
        raise ValueError("Wrong length")
    if positive is not None:
        bits = np.empty(count, "u1")
    out = np.zeros((n, MAX_SIGNS), np.int8)
    if profile == "uniform":
        k = np.arange(count)
        a, b = k % n, k // n
        if positive is not None:
            bits[:] = positive[a, b]
        out[a, b] = bits.astype(np.int8) * 2 - 1
        return out, bits
    valid = p["valid"][g]
    initial = p["hist"][g] + 1
    if profile == "broad":
        initial = np.rint(np.sqrt(initial)).astype("i8")
    prop = p["prop"][g].astype("i8")
    squared = prop * prop
    mass = apportion(initial * valid, valid)

    def gain(q, f, s):
        first = np.einsum("ni,nij->nj", q, f)
        return UNIT * np.einsum("ni,nij->nj", q, s) - first * first

    v = gain(mass, prop, squared)
    batch = (n + 1) // 2
    j = 0
    while j < count:
        where = v.argmax(1)
        rank = v[np.arange(n), where]
        m = min(batch, count - j, int((rank >= 0).sum()))
        if m <= 0:
            raise RuntimeError("No direction remains")
        a = np.argsort(-rank, kind="stable")[:m]
        b = where[a]
        if positive is not None:
            bits[j : j + m] = positive[a, b]
        flag = bits[j : j + m]
        out[a, b] = 2 * flag.astype(np.int8) - 1
        ll = prop[a, :, b]
        mass[a] = apportion(mass[a] * np.where(flag[:, None], ll, BINARY - ll), valid[a])
        v[a] = np.where(out[a] != 0, -1, gain(mass[a], prop[a], squared[a]))
        j += m
    return out, bits


def header(n, method, profile, cap, size, n_signs, raw, body):
    meta = HEADER.pack(
        MAGIC,
        1,
        METHODS.index(method),
        PROFILES.index(profile),
        REGION_BITS,
        n,
        cap,
        len(body),
        int(raw),
        size,
        n_signs,
        0,
        0,
    )[:-4]
    check = zlib.crc32(body, zlib.crc32(meta))
    return (meta + struct.pack("<I", check) + body).ljust(cap, b"\0")


def encode(g, positive, p, profile="active", method="local", cap=CAP):
    n = len(g)
    if not 1 <= n <= LIMIT or np.any((g < 0) | (g >= SIZE)):
        raise ValueError("Bad region index or length")
    regions = encode_regions(g, p["count"])
    raw = len(regions) * 8 >= n * REGION_BITS
    if raw:
        x = (g[:, None] >> np.arange(REGION_BITS)) & 1
        regions = np.packbits(x.astype("u1"), bitorder="little").tobytes()
    count = min(MAX_SIGNS * n, (cap - 32 - len(regions)) * 8)
    if count < 0:
        raise ValueError("Too many rows for this budget")
    signs, bits = schedule(profile, g, p, count, positive=positive)
    body = regions + np.packbits(bits, bitorder="little").tobytes()
    wire = header(n, method, profile, cap, len(regions), count, raw, body)
    rate = (signs != 0).sum(1)
    cost = dict(
        header=32,
        regions=len(regions),
        raw=int(raw),
        signs=count,
        rounding=(-count) % 8,
        padding=cap - 32 - len(body),
        min_signs=int(rate.min()),
        max_signs=int(rate.max()),
    )
    return wire, cost


def write(h, p, profile="active", method="local", cap=CAP):
    x = observe(h, p)
    g = vote(x, p)
    return encode(g, measure(x, g, p) >= 0, p, profile, method, cap)


def inspect(wire):
    if len(wire) < 32:
        raise ValueError("Incomplete header")
    magic, v, m, p, width, n, cap, size, raw, r, count, z, check = HEADER.unpack_from(wire)
    body = wire[32 : 32 + size]
    if (
        magic != MAGIC
        or v != 1
        or m >= len(METHODS)
        or p >= len(PROFILES)
        or width != REGION_BITS
        or not 1 <= n <= LIMIT
        or len(wire) != cap
        or raw > 1
        or z
        or r > size
        or len(body) != size
        or size != r + (count + 7) // 8
        or any(wire[32 + size :])
        or count != min(MAX_SIGNS * n, (cap - 32 - r) * 8)
        or check != zlib.crc32(body, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Invalid packet")
    return n, METHODS[m], PROFILES[p], cap, r, count, raw, body


def relabel(wire, method):
    n, _, pro, cap, r, count, raw, body = inspect(wire)
    return header(n, method, pro, cap, r, count, raw, body)


def parse(wire, p):
    n, m, profile, _, r, count, raw, body = inspect(wire)
    if raw:
        bits = np.unpackbits(np.frombuffer(body[:r], "u1"), bitorder="little")
        used = n * REGION_BITS
        if r != (used + 7) // 8 or bits[used:].any():
            raise ValueError("Bad group bits")
        groups = bits[:used].reshape(n, -1) @ (1 << np.arange(REGION_BITS))
    else:
        groups = decode_regions(body[:r], n, p["count"])
    bits = np.unpackbits(np.frombuffer(body[r:], "u1"), bitorder="little")
    if bits[count:].any():
        raise ValueError("Nonzero fill bits")
    signs, _ = schedule(profile, groups, p, count, bits=bits[:count])
    return m, PROFILES.index(profile), groups, signs.astype("f4")


def combine(p):
    return {**p, **policies(p)}
