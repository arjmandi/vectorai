"""One paid document up to 2,048 positions. Every decoding choice is in the header."""

import zlib

import numpy as np
from qa_wire import HEADER, MAX_SIGNS
from relation_order import TAGS, expand
from turn_planes import LEVELS, ll, run
from turn_range import shortest
from turn_wire import CONFIGS, finish, values

MAGIC = b"VAR2"
PROFILES = ("active", "broad", "uniform_mass")
PANEL = CONFIGS + tuple((gain, 24.0, alpha) for gain in (3, 6, 12) for alpha in (1.0, 4.0, 16.0))
SCHEDULE = tuple((a, b, c, profile) for profile in PROFILES for a, b, c in PANEL)


def traverse(q, level, count, profile, **options):
    if profile == "uniform_mass":
        q = dict(q, hist=np.zeros_like(q["hist"]))
        profile = "active"
    return run(q, level, count, profile=profile, **options)


LIMIT = 2048
METHODS = (
    "row",
    "once",
    "repeat",
    "fast",
    "position",
    "prior",
    "single",
    "frozen",
    "stack",
    "deep",
    "tied",
    "copy",
    "field",
    "text",
)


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
        or c >= len(SCHEDULE)
        or soft not in (0, 1)
        or len(body) != size
        or size != k + (count + 7) // 8
        or count != min(MAX_SIGNS * n, 8 * (cap - 32 - k))
        or any(w[32 + size :])
        or crc != zlib.crc32(body, zlib.crc32(w[:28]))
    ):
        raise ValueError("Bad relation packet")
    return f, body


def tag(w, method, soft=False):
    f, b = inspect(w)
    h = list(f)
    h[2], h[11] = METHODS.index(method), int(soft)
    return finish(h, b)


def write(p, g, x, cap, *, level, gain, slope=12.0, alpha=4.0, region=None, profile="active"):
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
    signs, b = traverse(q, level, count, profile, x=x)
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
        SCHEDULE.index((gain, slope, alpha, profile)),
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
        minimum=int(np.count_nonzero(signs, axis=1).min()),
        maximum=int(np.count_nonzero(signs, axis=1).max()),
        concentration=mass,
    )
    return w, rate


def read(w, p):
    f, body = inspect(w)
    _, _, m, r, t, n, _, _, c, k, count, soft, _ = f
    gain, slope, alpha, profile = SCHEDULE[c]
    groups = expand(body[:k], n, p, TAGS[t])
    b = np.unpackbits(np.frombuffer(body[k:], "u1"), bitorder="little")
    if b[count:].any():
        raise ValueError("Nonzero fill bits")
    q = values(p, groups, LEVELS[r], gain)
    s, _ = traverse(q, LEVELS[r], count, profile, bits=b[:count])
    return dict(
        g=groups,
        profile=profile,
        method=METHODS[m],
        soft=bool(soft),
        alpha=alpha,
        log_likelihood=ll(q, s, slope),
        signs=s,
        level=LEVELS[r],
        gain=gain,
        slope=slope,
    )
