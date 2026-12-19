"""Adaptive subset of pairwise observations, based on a paid marginal prefix."""

import struct
import zlib

import numpy as np
from qa_rate import BINARY, apportion
from qa_wire import HEADER
from surface_wire import MAGIC as BASE
from surface_wire import pack, relations, unpack

MAGIC = b"VSU1"
FRACTIONS = (2, 4, 8, 16, 32, 64, 128)
LAYOUTS = tuple((d, r) for d in FRACTIONS for r in (1, 2))
LIMIT = 2048


def quantities(n, layout):
    denominator, r = layout
    sites = max(5, (n + denominator - 1) // denominator)
    observations = sites * 2 * r
    reserve = (observations + 7) // 8
    return sites, observations, reserve


def uncertainty(p, g, b, profile):
    """Integer posterior in canonical plane order. Independent of any unseen measurement."""
    v = p["valid"][g]
    initial = p["hist"][g] + 1
    if profile == "broad":
        initial = np.rint(np.sqrt(initial)).astype("i8")
    q = apportion(initial * v, v)
    for k in range(b.shape[1]):
        active = np.flatnonzero(b[:, k])
        if len(active):
            pos = p["prop"][g[active], :, k].astype("i8")
            ll = np.where(b[active, k, None] > 0, pos, BINARY - pos)
            q[active] = apportion(q[active] * ll, v[active])
    return np.sum(q * q, axis=1)


def positions(p, packet, num):
    concentration = uncertainty(p, packet["g"], packet["signs"], packet["profile"])
    # Stable ties are ordered by source position. Keep the induced graph in source order.
    return np.sort(np.argsort(concentration, kind="stable")[:num])


def join(fields, payload):
    meta = HEADER.pack(*fields)[:-4]
    # VSP1 excludes its zero padding. The two outer formats protect every payload byte.
    checked = payload[: fields[7]] if fields[0] == BASE else payload
    check = zlib.crc32(checked, zlib.crc32(meta))
    return meta + struct.pack("<I", check) + payload


def compose(base, x, p, layout):
    prefix = unpack(base, p)
    n = len(prefix["g"])
    if x.shape[0] != n or prefix["edges"].shape[-1]:
        raise ValueError("Invalid individual prefix")
    count, nbits, extra = quantities(n, layout)
    idx = positions(p, prefix, count)
    y = relations(x[idx], layout[1])
    payload = base[32:] + np.packbits((y >= 0).ravel(), bitorder="little").tobytes()
    assert y.size == nbits and 32 + len(payload) == len(base) + extra
    fields = list(HEADER.unpack_from(base))
    fields[0], fields[4], fields[6], fields[11] = (
        MAGIC,
        LAYOUTS.index(layout),
        32 + len(payload),
        nbits,
    )
    return join(fields, payload)


def write(g, x, p, cap, layout, method="field", profile="active", slope=6.0, soft=False):
    if layout not in LAYOUTS or not 5 <= len(g) <= LIMIT or not 32 <= cap <= 65535:
        raise ValueError("Bad selective layout")
    count, nbits, extra = quantities(len(g), layout)
    base, c = pack(g, x, p, cap - extra, 0, method, profile, slope, soft)
    w = compose(base, x, p, layout)
    rate = dict(c, sites=count, pair=nbits, rounding=c["rounding"] + 8 * extra - nbits)
    assert (
        len(w) == cap
        and 8 * (rate["header"] + rate["regions"] + rate["padding"])
        + rate["pair"]
        + rate["rounding"]
        + rate["unary"]
        == cap * 8
    )
    return w, rate


def read(w, p):
    if len(w) < 32:
        raise ValueError("Truncated selective header")
    fields = list(HEADER.unpack_from(w))
    if (
        fields[0] != MAGIC
        or fields[4] >= len(LAYOUTS)
        or not 5 <= fields[5] <= LIMIT
        or fields[6] != len(w)
        or fields[-1] != zlib.crc32(w[32:], zlib.crc32(w[:28]))
    ):
        raise ValueError("Corrupt selective packet")
    n = fields[5]
    layout = LAYOUTS[fields[4]]
    count, nbits, extra = quantities(n, layout)
    if fields[11] != nbits or len(w) < 32 + extra or fields[7] > len(w) - 32 - extra:
        raise ValueError("Incorrect pair budget")
    raw = np.unpackbits(np.frombuffer(w[-extra:], "u1"), bitorder="little")
    if raw[nbits:].any():
        raise ValueError("Corrupt pair padding")
    fields[0], fields[4], fields[6], fields[11] = BASE, 0, len(w) - extra, 0
    base = unpack(join(fields, w[32:-extra]), p)
    index = positions(p, base, count)
    edges = (raw[:nbits].astype("i1") * 2 - 1).reshape(count, 2, layout[1])
    return base, index, edges


def subgraph(packet, idx, edges):
    return dict(packet, g=packet["g"][idx], signs=packet["signs"][idx], edges=edges)
