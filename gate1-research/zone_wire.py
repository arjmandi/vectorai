"""Two local settings with no private map. All choices use the existing header."""

import numpy as np
from angular_planes import ll
from counter_reader import METHODS
from qa_wire import HEADER, MAX_SIGNS
from relation_order import TAGS, expand, shortest
from relation_wire import LIMIT
from turn_planes import LEVELS
from turn_wire import finish, values
from zone_planes import PLANS, acquire

MAGIC = b"VAZ2"


def inspect(w):
    if len(w) < 32:
        raise ValueError("Missing header")
    f = HEADER.unpack_from(w)
    magic, v, m, r, t, n, cap, size, code, k, count, soft, _ = f
    if (
        magic != MAGIC
        or v != 1
        or m >= len(METHODS)
        or r != LEVELS.index(1)
        or t >= len(TAGS)
        or not 1 <= n <= LIMIT
        or len(w) != cap
        or code >= len(PLANS)
        or not 0 < k <= size <= cap - 32
        or soft not in (0, 1)
        or size != k + (count + 7) // 8
        or count != min(MAX_SIGNS * n, 8 * (cap - k - 32))
    ):
        raise ValueError("Bad zone dimensions")
    body = w[32 : 32 + size]
    if finish(f, body) != w:
        raise ValueError("Corrupt or padded packet")
    if count % 8 and body[-1] >> (count % 8):
        raise ValueError("Nonzero fill bits")
    return f, body


def tag(w, method, soft):
    f, body = inspect(w)
    h = list(f)
    h[2], h[11] = METHODS.index(method), int(soft)
    if h[11] not in (0, 1):
        raise ValueError("Unknown lift")
    return finish(h, body)


def write(p, g, x, cap, profile, mask, *, region=None):
    if not 1 <= len(g) <= LIMIT or not 32 <= cap <= 65535:
        raise ValueError("Invalid source geometry")
    order, groups = shortest(g, p) if region is None else region
    k = len(groups)
    count = min(MAX_SIGNS * len(g), 8 * (cap - k - 32))
    if count < 0:
        raise ValueError("Insufficient bytes for regions")
    q = values(p, g, 1, 12)
    _, c, b = acquire(q, g, count, profile, mask, x=x)
    body = groups + np.packbits(b, bitorder="little").tobytes()
    f = (
        MAGIC,
        1,
        0,
        LEVELS.index(1),
        TAGS.index(order),
        len(g),
        cap,
        len(body),
        PLANS.index((profile, mask)),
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
        rounding=(-count) % 8,
        translated=int(np.count_nonzero(c)),
        padding=cap - len(body) - 32,
        concentration=order,
    )
    return w, rate


def read(w, p):
    f, b = inspect(w)
    _, _, m, _, t, n, _, _, code, k, count, soft, _ = f
    g = expand(b[:k], n, p, TAGS[t])
    profile, mask = PLANS[code]
    bits = np.unpackbits(np.frombuffer(b[k:], "u1"), bitorder="little")[:count]
    q = values(p, g, 1, 12)
    s, c, _ = acquire(q, g, count, profile, mask, bits=bits)
    return dict(
        g=g,
        method=METHODS[m],
        soft=bool(soft),
        alpha=4.0,
        log_likelihood=ll(q, s, c, 24.0),
        signs=s,
        center=c,
        level=1,
        gain=12,
        slope=24.0,
        profile=profile,
        mask=mask,
        divisor=128,
    )
