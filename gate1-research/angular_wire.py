"""Translated adaptive signs. The fixed header contains every decoder option."""

import zlib
from itertools import product

import numpy as np
from angular_planes import acquire, ll
from qa_wire import HEADER, MAX_SIGNS
from relation_order import TAGS, expand, shortest
from relation_wire import LIMIT, METHODS
from turn_planes import LEVELS
from turn_wire import finish, values

MAGIC = b"VAO1"
SCHEDULE = tuple(product((6, 12), (12.0, 24.0, 48.0), ("active", "broad"), (0, 384, 768)))
BATCHES = (2, 4, 8, 16, 32, 128, 0)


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
        or t >= len(TAGS)
        or not 1 <= n <= LIMIT
        or cap != len(w)
        or not 0 < k <= size
        or c >= len(SCHEDULE) * len(BATCHES)
        or soft not in (0, 1)
        or len(body) != size
        or size != k + (count + 7) // 8
        or count != min(MAX_SIGNS * n, 8 * (cap - 32 - k))
        or any(w[32 + size :])
        or crc != zlib.crc32(body, zlib.crc32(w[:28]))
    ):
        raise ValueError("Bad angular packet")
    return f, body


def tag(w, method, soft=False):
    f, b = inspect(w)
    h = list(f)
    h[2], h[11] = METHODS.index(method), int(soft)
    return finish(h, b)


def write(p, g, x, cap, *, level, gain, slope, profile, shift, region=None, divisor=2):
    n = len(g)
    if not 1 <= n <= LIMIT or not 32 <= cap <= 65535:
        raise ValueError("Invalid source geometry")
    mass, groups = shortest(g, p) if region is None else region
    k = len(groups)
    count = min(MAX_SIGNS * n, 8 * (cap - k - 32))
    if count < 0:
        raise ValueError("Insufficient bytes for regions")
    q = values(p, g, level, gain)
    s, c, b = acquire(q, level, gain, count, profile, shift, x=x, divisor=divisor)
    body = groups + np.packbits(b, bitorder="little").tobytes()
    f = (
        MAGIC,
        1,
        0,
        LEVELS.index(level),
        TAGS.index(mass),
        n,
        cap,
        len(body),
        SCHEDULE.index((gain, slope, profile, shift)) + len(SCHEDULE) * BATCHES.index(divisor),
        k,
        count,
        0,
        0,
    )
    w = finish(f, body)
    rate = dict(
        header=32,
        regions=k,
        signs=count,
        padding=cap - len(body) - 32,
        rounding=(-count) % 8,
        translated=int(np.count_nonzero(c)),
        minimum=int(np.count_nonzero(s, axis=1).min()),
        maximum=int(np.count_nonzero(s, axis=1).max()),
        concentration=mass,
    )
    return w, rate


def read(w, p):
    f, body = inspect(w)
    _, _, m, r, t, n, _, _, code, k, count, soft, _ = f
    batch, option = divmod(code, len(SCHEDULE))
    divisor = BATCHES[batch]
    gain, slope, profile, shift = SCHEDULE[option]
    g = expand(body[:k], n, p, TAGS[t])
    b = np.unpackbits(np.frombuffer(body[k:], "u1"), bitorder="little")
    if b[count:].any():
        raise ValueError("Nonzero fill bits")
    q = values(p, g, LEVELS[r], gain)
    s, c, _ = acquire(q, LEVELS[r], gain, count, profile, shift, bits=b[:count], divisor=divisor)
    return dict(
        g=g,
        profile=profile,
        method=METHODS[m],
        soft=bool(soft),
        alpha=4.0,
        log_likelihood=ll(q, s, c, slope),
        signs=s,
        center=c,
        level=LEVELS[r],
        gain=gain,
        slope=slope,
        shift=shift,
        divisor=divisor,
    )
