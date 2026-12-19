"""Spend the last few paid signs on unresolved polarity contrasts in public direction space."""

import numpy as np
from angular_planes import acquire, ll
from angular_wire import MAGIC as BASE
from angular_wire import inspect
from counter_reader import METHODS
from qa_wire import HEADER
from turn_planes import GRID, butterfly
from turn_wire import finish, values

MAGIC = b"VAP1"
WORDS = (
    "not",
    "n't",
    "never",
    "no",
    "without",
    "neither",
    "nor",
    "nothing",
    "none",
    "cannot",
    "nowhere",
    "nobody",
)
LIMIT = 4
T = 1 << 20
OFFSETS = np.array([0, 384, -384], dtype=np.int64)


def marker(tok):
    return np.array(
        [
            tok.decode([j], skip_special_tokens=False).strip().casefold() in WORDS
            for j in range(tok.get_vocab_size())
        ]
    )


def matches(t, s, c, valid):
    positive = t >= c[:, None, :] * (T // GRID)
    return ((np.where(positive, 1, -1) * s[:, None, :]) >= 0).all(2) & valid


def conflict(agree, neg):
    left = (agree & neg).sum(1)
    right = (agree & ~neg).sum(1)
    return left * right


def contrast(t, s, agree, neg):
    """Minimize the worst number of remaining cross-class pairs. Ties prefer larger margins."""
    cross = conflict(agree, neg)
    best = None
    for i in np.flatnonzero(cross):
        live = agree[i]
        a = t[i, live][:, :, None] - OFFSETS[None, None, :] * (T // GRID)
        left = neg[i, live]
        yes = (a[left] >= 0).sum(0)
        no = (a[~left] >= 0).sum(0)
        remaining = np.maximum(yes * no, (int(left.sum()) - yes) * (int((~left).sum()) - no))
        gain = np.where(s[i, :, None] == 0, cross[i] - remaining, 0)
        gap = np.abs(a).min(0)
        j, k = np.unravel_index((gain * (2**35) + np.minimum(gap, 2**35 - 1)).argmax(), gain.shape)
        item = (int(gain[j, k]), int(gap[j, k]), -int(i), -int(j), -int(k))
        if item[0] > 0 and (best is None or item > best):
            best = item
    if best is None:
        return None
    _, _, i, j, k = best
    return -i, -j, int(OFFSETS[-k])


def spend(q, neg, count, prefix, tail, *, x=None):
    if len(prefix) + len(tail) != count or not 0 <= len(tail) <= LIMIT:
        raise ValueError("Invalid suffix price")
    s, c, _ = acquire(q, 1, 12, len(prefix), "active", 384, bits=prefix, divisor=128)
    t = np.rint(q["expected"].astype("f8") * T).astype("i8")
    keep = matches(t, s, c, q["valid"])
    if x is not None:
        z = butterfly(x, 1)[:, 0] / np.sqrt(2.0) * GRID
    tasks = []
    for j in range(len(tail)):
        choice = contrast(t, s, keep, neg)
        if choice is None:
            if x is None and np.any(tail[j:]):
                raise ValueError("Nonzero unused polarity bit")
            break
        a, b, off = choice
        if x is not None:
            tail[j] = int(z[a, b] >= off)
        bit = int(tail[j])
        if bit not in (0, 1):
            raise ValueError("Invalid measurement")
        s[a, b] = 2 * bit - 1
        c[a, b] = off
        keep[a] &= (t[a, :, b] >= off * (T // GRID)) == bool(bit)
        tasks.append([a, b, off])
    return (
        s,
        c,
        dict(conflicts=int(conflict(keep, neg).sum()), unused=len(tail) - len(tasks), tasks=tasks),
    )


def header(w):
    if len(w) < 32:
        raise ValueError("Header missing")
    f = list(HEADER.unpack_from(w))
    if f[0] != MAGIC or f[2] >= len(METHODS) or f[6] != len(w) or f[11] > min(LIMIT, f[10]):
        raise ValueError("Unknown format or rate")
    body = w[32 : 32 + f[7]]
    if len(body) != f[7] or finish(f, body) != w:
        raise ValueError("Bad integrity or length")
    ordinary = f.copy()
    ordinary[0], ordinary[2], ordinary[11] = BASE, 0, 0
    inspect(finish(ordinary, body))
    return f, body


def original(w, method):
    f, b = inspect(w)
    fields = list(f)
    fields[0], fields[2], fields[11] = MAGIC, METHODS.index(method), 0
    return finish(fields, b)


def tag(w, method):
    f, b = header(w)
    f[2] = METHODS.index(method)
    return finish(f, b)


def primitives(p, f, body, dictionary):
    from angular_wire import BATCHES, SCHEDULE
    from relation_order import TAGS, expand
    from turn_planes import LEVELS

    batch, code = divmod(f[8], len(SCHEDULE))
    if (LEVELS[f[3]], BATCHES[batch], SCHEDULE[code]) != (1, 128, (12, 24.0, "active", 384)):
        raise ValueError("Wrong pilot schedule")
    n, k, count = f[5], f[9], f[10]
    bits = np.unpackbits(np.frombuffer(body[k:], "u1"), bitorder="little")
    if bits[count:].any():
        raise ValueError("Invalid high bits")
    g = expand(body[:k], n, p, TAGS[f[4]])
    q = values(p, g, 1, 12)
    return g, q, dictionary[p["groups"][g]], bits[:count]


def repair(w, p, dictionary, x):
    f, b = inspect(w)
    g, q, neg, bits = primitives(p, f, b, dictionary)
    if x.shape != (len(g), 48) or not np.isfinite(x).all():
        raise ValueError("Directions missing")
    best = None
    for r in range(min(LIMIT, len(bits)) + 1):
        m = len(bits) - r
        tail = np.zeros(r, "u1")
        _, _, info = spend(q, neg, len(bits), bits[:m], tail, x=x)
        if r == 0:
            previous = info["conflicts"]
        if best is None or info["conflicts"] < best[1]["conflicts"]:
            fields = list(f)
            fields[0], fields[2], fields[11] = MAGIC, METHODS.index("field"), r
            payload = b[: f[9]] + np.packbits(np.r_[bits[:m], tail], bitorder="little").tobytes()
            best = finish(fields, payload), dict(**info, discarded=r, previous=previous)
        if info["conflicts"] == 0:
            break
    return best


def read(w, p, dictionary):
    f, b = header(w)
    g, q, neg, bits = primitives(p, f, b, dictionary)
    j = len(bits) - f[11]
    s, c, info = spend(q, neg, len(bits), bits[:j], bits[j:])
    pkt = dict(
        g=g,
        method=METHODS[f[2]],
        signs=s,
        center=c,
        log_likelihood=ll(q, s, c, 24.0),
        alpha=4.0,
        level=1,
        gain=12,
    )
    return pkt, dict(**info, discarded=f[11])
