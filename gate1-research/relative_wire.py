"""One bit compares two continuous signs. No paid site belongs to two groups."""

import zlib
from itertools import product

import numpy as np
from angular_planes import acquire, ll
from angular_wire import SCHEDULE
from qa_wire import HEADER, MAX_SIGNS
from relation_order import TAGS, expand, shortest
from relation_wire import LIMIT, METHODS
from turn_planes import GRID, LEVELS, butterfly
from turn_wire import finish, values

MAGIC = b"VAG1"
BUDGET = (96, 240, 456)
DESIGNS = ("individual", "near", "spread")
SCHEMES = tuple(product(SCHEDULE, BUDGET, DESIGNS))
DIVISORS = (2, 128)


def spec(w):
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
        or c >= len(SCHEMES) * len(DIVISORS)
        or soft not in (0, 1)
        or len(body) != size
        or size != k + (count + 7) // 8
        or count != min(MAX_SIGNS * n, 8 * (cap - 32 - k))
        or any(w[32 + size :])
        or crc != zlib.crc32(body, zlib.crc32(w[:28]))
    ):
        raise ValueError("Malformed relative measurements")
    return f, body


def tag(w, method, soft=False):
    f, b = spec(w)
    h = list(f)
    h[2], h[11] = METHODS.index(method), int(soft)
    return finish(h, b)


def layout(budget, kind):
    if budget not in BUDGET or kind not in DESIGNS:
        raise ValueError("Unknown observation geometry")
    if kind == "individual":
        return np.arange(budget).reshape(budget, 1)
    if kind == "near":
        return np.arange(budget * 4 // 3).reshape(-1, 4)
    return np.arange(budget * 4 // 3).reshape(4, -1).T


def write(
    p, g, x, cap, *, level, gain, slope, profile, shift, budget, kind, region=None, divisor=2
):
    n = len(g)
    if not 1 <= n <= LIMIT or not 32 <= cap <= 65535:
        raise ValueError("Invalid source geometry")
    mass, groups = shortest(g, p) if region is None else region
    k = len(groups)
    count = min(MAX_SIGNS * n, 8 * (cap - k - 32))
    ix = layout(budget, kind)
    q = values(p, g, level, gain)
    _, _, b, (a, u, c) = acquire(
        q, level, gain, count - budget, profile, shift, x=x, next_planes=ix.size, divisor=divisor
    )
    z = butterfly(x, level)[:, 0] / np.sqrt(2.0**level)
    bit = (z[a, u] * GRID >= c)[ix]
    transmitted = bit if kind == "individual" else bit[:, 1:] == bit[:, :1]
    obs = np.concatenate((b, transmitted.ravel())).astype("u1")
    assert len(obs) == count
    body = groups + np.packbits(obs, bitorder="little").tobytes()
    scheme = ((gain, slope, profile, shift), budget, kind)
    f = (
        MAGIC,
        1,
        0,
        LEVELS.index(level),
        TAGS.index(mass),
        n,
        cap,
        len(body),
        SCHEMES.index(scheme) + len(SCHEMES) * DIVISORS.index(divisor),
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
        prefix=count - budget,
        terminal=budget,
        sites=ix.size,
        concentration=mass,
    )
    return w, rate


def read(w, p):
    f, body = spec(w)
    _, _, m, r, t, n, _, _, code, k, count, soft, _ = f
    d, opt = divmod(code, len(SCHEMES))
    divisor = DIVISORS[d]
    (gain, slope, profile, shift), budget, kind = SCHEMES[opt]
    g = expand(body[:k], n, p, TAGS[t])
    b = np.unpackbits(np.frombuffer(body[k:], "u1"), bitorder="little")
    if count < budget or b[count:].any():
        raise ValueError("Bad sign count")
    q = values(p, g, LEVELS[r], gain)
    ix = layout(budget, kind)
    prefix = count - budget
    s, c, _, (a, u, h) = acquire(
        q,
        LEVELS[r],
        gain,
        prefix,
        profile,
        shift,
        bits=b[:prefix],
        next_planes=ix.size,
        divisor=divisor,
    )
    delta = q["expected"][a, :, u] - h[:, None].astype("f4") / GRID
    tail = b[prefix:count].astype("i1") * 2 - 1
    if kind == "individual":
        rel = tail.reshape(-1, 1)
    else:
        rel = np.column_stack((np.ones(len(ix), "i1"), tail.reshape(-1, 3)))
    scores = slope * delta[ix] * rel[:, :, None]
    return dict(
        g=g,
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
        budget=budget,
        kind=kind,
        sites=a[ix],
        axis=u[ix],
        threshold=h[ix],
        scores=scores,
    )
