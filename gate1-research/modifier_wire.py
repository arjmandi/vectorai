"""Adaptive half-spaces for operator contrasts. All positions are chosen by the decoder."""

import numpy as np
from angular_planes import acquire, ll
from angular_wire import MAGIC as BASE
from angular_wire import inspect
from counter_reader import METHODS
from polarity_wire import WORDS, primitives
from qa_wire import HEADER
from turn_planes import GRID, butterfly
from turn_wire import finish

MAGIC = b"VAM1"
ADVERBS = (
    "also",
    "still",
    "then",
    "later",
    "often",
    "once",
    "always",
    "originally",
    "actually",
    "already",
    "first",
)
AUXILIARY = (
    "is",
    "was",
    "are",
    "were",
    "has",
    "had",
    "have",
    "can",
    "could",
    "would",
    "will",
    "should",
    "may",
    "might",
    "does",
    "did",
    "do",
)
LABELS = (*WORDS, *ADVERBS)
OFFSETS = np.array([0, 384, -384], dtype=np.int64)
LIMIT = 64
STYLES = ("equal", "frequency", "auxiliary")


def dictionary(tok):
    def item(j):
        s = tok.decode([j], skip_special_tokens=False).strip().casefold()
        return (1 + LABELS.index(s) if s in LABELS else 0, int(s in AUXILIARY))

    return np.array([item(j) for j in range(tok.get_vocab_size())], dtype="i8")


def code(tail, style, soft=False):
    if not 0 <= tail <= LIMIT:
        raise ValueError("Invalid modifier bit count")
    return (tail * len(STYLES) + STYLES.index(style)) * 2 + int(bool(soft))


def header(w):
    if len(w) < 32:
        raise ValueError("Incomplete modifier header")
    f = list(HEADER.unpack_from(w))
    count, k = divmod(f[11] // 2, len(STYLES))
    if f[0] != MAGIC or f[2] >= len(METHODS) or f[6] != len(w) or count > min(LIMIT, f[10]):
        raise ValueError("Invalid modifier record")
    b = w[32 : 32 + f[7]]
    if len(b) != f[7] or finish(f, b) != w:
        raise ValueError("Bad padding, length or checksum")
    base = f.copy()
    base[0], base[2], base[11] = BASE, 0, 0
    inspect(finish(base, b))
    return f, b, count, STYLES[k]


def tag(w, method, soft=False):
    f, b, n, style = header(w)
    f[2], f[11] = METHODS.index(method), code(n, style, soft)
    return finish(f, b)


def labels(q, meta, used, center):
    t = np.rint(q["expected"] * GRID).astype("i8")
    keep = (((2 * (t >= center[:, None, :]).astype("i8") - 1) * used[:, None, :]) >= 0).all(2) & q[
        "valid"
    ]
    return t, keep, meta[:, :, 0], meta[:, :, 1]


def pairs(keep, kinds):
    i, j = np.where(keep & (kinds != 0))
    if len(i) == 0:
        return 0
    rivals = keep[i] & (kinds[i] != kinds[i, j, None])
    live = (kinds[i] == 0) | (np.arange(keep.shape[1])[None, :] < j[:, None])
    return int(np.count_nonzero(rivals & live))


def best(i, t, keep, kinds, aux, hist, used, style):
    live = keep[i]
    group = kinds[i, live]
    if len(group) < 2 or np.all(group == group[0]):
        return None
    diff = np.triu(group[:, None] != group[None, :], 1)
    a, b = np.nonzero(diff)
    weights = hist[i, live]
    if style == "equal":
        weights = np.ones_like(weights)
    else:
        weights = 1 + 4096 * weights // int(weights.sum())
    factor = 1
    if style == "auxiliary" and i:
        mass = hist[i - 1] * keep[i - 1]
        factor += 63 * int(mass @ aux[i - 1]) // max(1, int(mass.sum()))
    gap = t[i, live, :, None] - OFFSETS[None, None, :]
    positive = gap >= 0
    cross = positive[a] != positive[b]
    separation = np.einsum("i,ijk->jk", weights[a] * weights[b], cross)
    scores = np.where(used[i, :, None] == 0, separation * factor, 0)
    value = int(scores.max())
    if not value:
        return None
    margin = np.where(scores == value, np.abs(gap).min(0), -1)
    j, k = np.unravel_index(margin.argmax(), margin.shape)
    return value, int(margin[j, k]), -i, -int(j), -int(k)


def assign(q, meta, bits, n, style, x=None):
    if style not in STYLES or not 0 <= n <= min(LIMIT, len(bits)):
        raise ValueError("Bad modifier profile")
    m = len(bits) - n
    s, c, _ = acquire(q, 1, 12, m, "active", 384, bits=bits[:m], divisor=128)
    t, keep, kinds, aux = labels(q, meta, s, c)
    hist = np.asarray(q["hist"], dtype="i8") + 1
    if np.min(hist) <= 0 or np.max(hist) > 2**32:
        raise ValueError("Unexpected shared count scale")
    if x is not None:
        if x.shape != s.shape or not np.isfinite(x).all():
            raise ValueError("Invalid directions")
        z = butterfly(x, 1)[:, 0] / np.sqrt(2.0) * GRID
    tasks = []
    initial = pairs(keep, kinds)
    active = {}

    def refresh(j):
        if j >= len(keep):
            return
        cand = best(j, t, keep, kinds, aux, hist, s, style)
        if cand is None:
            active.pop(j, None)
        else:
            active[j] = cand

    if n:
        for i in np.flatnonzero((keep & (kinds != 0)).any(1)):
            refresh(int(i))
    for j in range(m, len(bits)):
        if not active:
            if bits[j:].any():
                raise ValueError("Nonzero unused modifier signs")
            break
        _, _, a, b, k = max(active.values())
        i, col, off = -a, -b, int(OFFSETS[-k])
        if x is not None:
            bits[j] = int(z[i, col] >= off)
        bit = int(bits[j])
        s[i, col] = 2 * bit - 1
        c[i, col] = off
        keep[i] &= (t[i, :, col] >= off) == bool(bit)
        tasks.append((i, col, off))
        refresh(i)
        refresh(i + 1)
    return (
        s,
        c,
        dict(conflicts=pairs(keep, kinds), initial=initial, unused=n - len(tasks), tasks=tasks),
    )


def write(w, p, bank, x, n, style):
    f, body = inspect(w)
    fields = list(f)
    fields[0], fields[2], fields[11] = MAGIC, METHODS.index("field"), code(n, style)
    _, q, meta, bits = primitives(p, f, body, bank)
    if n:
        bits[len(bits) - n :] = 0
    _, _, info = assign(q, meta, bits, n, style, x)
    raw = body[: f[9]] + np.packbits(bits, bitorder="little").tobytes()
    return finish(fields, raw), info


def read(w, p, bank):
    f, b, n, style = header(w)
    g, q, meta, bits = primitives(p, f, b, bank)
    s, c, info = assign(q, meta, bits, n, style)
    return dict(
        g=g,
        method=METHODS[f[2]],
        signs=s,
        center=c,
        level=1,
        gain=12,
        alpha=4.0,
        soft=bool(f[11] % 2),
        log_likelihood=ll(q, s, c, 24.0),
    ), info
