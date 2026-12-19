"""One record. The observations summarize comparisons between public directions."""

import zlib

import numpy as np
from qa_wire import HEADER
from selective_wire import join, positions
from surface_field import K, local
from surface_wire import MAGIC as BASE
from surface_wire import METHODS as OLD_MODES
from surface_wire import pack, unpack

MAGIC = b"VAG1"
METHODS = ("individual", "possible", "forced", "cover", "once", "bp", "damped", "euler", "field")
KINDS = ("minimum", "sum", "separate")
DEGREES = (4, 2, 8)
MAX_BYTES = 128
SEED = 690559
BITS = (8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256)


def graph(n, bits, degree=4):
    if (
        n < 5
        or degree not in DEGREES
        or not 1 <= bits <= 8 * MAX_BYTES
        or bits % degree
        or bits % 8
    ):
        raise ValueError("Invalid group dimensions")
    r = np.random.Generator(np.random.PCG64(SEED))
    count = bits // degree
    return np.stack([layer * count + r.permutation(n) % count for layer in range(degree)], axis=0)


def basis(p, packet):
    s = local(p, packet["g"], packet["signs"], packet["slope"])
    idx = np.argsort(-s, axis=1, kind="stable")[:, :K]
    u = p["groups"][packet["g"][:, None], idx]
    logits = np.take_along_axis(s, idx, axis=1)
    return u, logits


def contrasts(x, d, ids):
    a, b = d[ids[:, 0]], d[ids[:, 1]]
    delta = a - b
    return np.einsum("nd,nd->n", x, delta) / np.maximum(
        0.5 * np.einsum("nd,nd->n", delta, delta), 1.0e-7
    )


def measure(z, link, bits, kind):
    if kind == "minimum":
        scores = np.full(bits, np.inf)
        for part in link:
            np.minimum.at(scores, part, z)
        return scores < 0.0
    if kind == "sum":
        q = 0.5 * (1.0 - np.tanh(4.0 * z))
        sizes = sum(np.bincount(part, q, minlength=bits) for part in link)
        return sizes > 0.5
    raise ValueError("Unsupported pooled measurement")


def features(g, measurements, x, d, p, cap, bits, degree=4, profile="active", slope=6.0):
    if bits not in range(8, 8 * MAX_BYTES + 1, 8) or cap <= bits // 8 + 32 or cap > 65535:
        raise ValueError("Invalid pool bit count")
    w, cost = pack(g, measurements, p, cap - bits // 8, mode="row", profile=profile, slope=slope)
    prefix = unpack(w, p)
    ids, logits = basis(p, prefix)
    z = contrasts(x, d, ids)
    if not np.isfinite(z).all():
        raise ValueError("Invalid contrast")
    link = graph(len(ids), bits, degree)
    return dict(
        w=w,
        ids=ids,
        logits=logits,
        z=z,
        prefix=prefix,
        link=link,
        degree=degree,
        bits=bits,
        rate=dict(cost, pool=bits),
    )


def pack_observations(data, p, kind="minimum", method="field"):
    deg, bits, base, z = data["degree"], data["bits"], data["w"], data["z"]
    if kind == "separate":
        if method != "individual" or bits > len(z):
            raise ValueError("Invalid separate treatment")
        y = z[positions(p, data["prefix"], bits)] < 0.0
    else:
        if method == "individual":
            raise ValueError("Direct individual mode requires individual observations")
        y = measure(z, data["link"], bits, kind)
    body = base[32:] + np.packbits(y, bitorder="little").tobytes()
    f = list(HEADER.unpack_from(base))
    f[0], f[2], f[4] = (
        MAGIC,
        METHODS.index(method),
        KINDS.index(kind) + len(KINDS) * DEGREES.index(deg),
    )
    f[6], f[11] = 32 + len(body), bits
    return join(f, body)


def read(w, p):
    if len(w) <= 32:
        raise ValueError("Truncated packet")
    f = list(HEADER.unpack_from(w))
    if (
        f[0] != MAGIC
        or f[1] != 1
        or f[2] >= len(METHODS)
        or f[4] >= len(KINDS) * len(DEGREES)
        or f[6] != len(w)
        or f[11] not in range(8, 8 * MAX_BYTES + 1, 8)
        or f[-1] != zlib.crc32(w[32:], zlib.crc32(w[:28]))
    ):
        raise ValueError("Damaged group comparison record")
    method = METHODS[f[2]]
    kind = KINDS[f[4] % len(KINDS)]
    degree = DEGREES[f[4] // len(KINDS)]
    bits = f[11]
    extra = bits // 8
    if (method == "individual") != (kind == "separate") or f[7] + 32 + extra > len(w):
        raise ValueError("Invalid partial payload")
    f[0], f[2], f[4], f[6], f[11] = BASE, OLD_MODES.index("row"), 0, len(w) - extra, 0
    base = unpack(join(f, w[32:-extra]), p)
    ids, logits = basis(p, base)
    y = np.unpackbits(np.frombuffer(w[-extra:], "u1"), bitorder="little").astype(bool)
    link = graph(len(ids), bits, degree)
    if method == "individual" and bits > len(ids):
        raise ValueError("Too many individual contrasts")
    selected = positions(p, base, bits) if method == "individual" else None
    return dict(ids=ids, logits=logits, y=y, link=link, selected=selected, kind=kind, method=method)
