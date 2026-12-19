"""An ordered region stream plus adaptive real-plane observations, including all choices."""

import struct
import zlib

import numpy as np
from qa_wire import HEADER, MAX_SIGNS
from repeat_law import Repeat
from turn_planes import GAINS, LEVELS, ll, parameters, run
from turn_range import CONCENTRATIONS, decode, shortest

MAGIC = b"VAT1"
METHODS = ("row", "once", "fast", "direct", "damped", "exact", "euler", "field")
ALPHA = (1.0, 4.0, 16.0)
SLOPE = (6.0, 12.0)
LIMIT = 1024
CONFIGS = tuple((a, b, c) for a in GAINS for b in SLOPE for c in ALPHA)


def values(p, g, level, gain):
    return parameters(dict(p, cdf=p[f"cdf{gain}"]), g, level)


def finish(fields, body):
    meta = HEADER.pack(*fields)[:-4]
    check = zlib.crc32(body, zlib.crc32(meta))
    return (meta + struct.pack("<I", check) + body).ljust(fields[6], b"\0")


def write(
    p, g, x, cap, method="row", level=1, gain=6, slope=12.0, alpha=4.0, soft=False, region=None
):
    n = len(g)
    if (
        not 1 <= n <= LIMIT
        or not 32 <= cap <= 65535
        or x.shape != (n, MAX_SIGNS)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid source geometry")
    mass, groups = shortest(g, p["count"]) if region is None else region
    k = len(groups)
    count = min(MAX_SIGNS * n, 8 * (cap - k - 32))
    if count < 0:
        raise ValueError("Insufficient bytes for regions")
    q = values(p, g, level, gain)
    signs, b = run(q, level, count, x=x)
    body = groups + np.packbits(b, bitorder="little").tobytes()
    f = (
        MAGIC,
        1,
        METHODS.index(method),
        LEVELS.index(level),
        CONCENTRATIONS.index(mass),
        n,
        cap,
        len(body),
        CONFIGS.index((gain, slope, alpha)),
        k,
        count,
        int(soft),
        0,
    )
    w = finish(f, body)
    rate = dict(
        header=32,
        regions=k,
        signs=count,
        padding=cap - len(body) - 32,
        rounding=(-count) % 8,
        minimum=int((signs != 0).sum(1).min()),
        maximum=int((signs != 0).sum(1).max()),
        concentration=mass,
    )
    return w, rate


def inspect(w):
    if len(w) < 32:
        raise ValueError("Missing header")
    f = HEADER.unpack_from(w)
    tag, v, m, r, t, n, cap, size, c, k, count, soft, crc = f
    body = w[32 : 32 + size]
    if (
        tag != MAGIC
        or v != 1
        or m >= len(METHODS)
        or r >= len(LEVELS)
        or t >= len(CONCENTRATIONS)
        or not 1 <= n <= LIMIT
        or cap != len(w)
        or not 0 < k <= size
        or c >= len(CONFIGS)
        or soft not in (0, 1)
        or len(body) != size
        or size != k + (count + 7) // 8
        or count != min(MAX_SIGNS * n, 8 * (cap - 32 - k))
        or any(w[32 + size :])
        or crc != zlib.crc32(body, zlib.crc32(w[:28]))
    ):
        raise ValueError("Invalid ordered record")
    return f, body


def tag(w, method, soft=False):
    f, b = inspect(w)
    h = list(f)
    h[2], h[11] = METHODS.index(method), int(soft)
    return finish(h, b)


def read(w, p):
    f, body = inspect(w)
    _, _, m, r, t, n, _, _, c, k, count, soft, _ = f
    gain, slope, alpha = CONFIGS[c]
    groups = decode(body[:k], n, p["count"], CONCENTRATIONS[t])
    b = np.unpackbits(np.frombuffer(body[k:], "u1"), bitorder="little")
    if b[count:].any():
        raise ValueError("Nonzero fill bits")
    q = values(p, groups, LEVELS[r], gain)
    s, _ = run(q, LEVELS[r], count, bits=b[:count])
    return dict(
        g=groups,
        method=METHODS[m],
        soft=bool(soft),
        alpha=alpha,
        log_likelihood=ll(q, s, slope),
        signs=s,
        level=LEVELS[r],
        gain=gain,
        slope=slope,
    )


def posterior(packet, p, method=None, steps=12):
    f = Repeat(packet["g"], p, packet["log_likelihood"], packet["alpha"])
    prob = f.predict(method or packet["method"], steps)
    return prob, f.calls


def initial(g, p, q, embeddings, soft):
    idx = p["groups"][g]
    ids = idx[np.arange(len(g)), q.argmax(1)]
    if not soft:
        return embeddings[ids], ids
    out = []
    for i in range(0, len(ids), 32):
        out.append(np.einsum("nk,nkd->nd", q[i : i + 32].astype("f4"), embeddings[idx[i : i + 32]]))
    return np.concatenate(out), ids
