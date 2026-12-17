"""Book vector construction in one or two passes. No learning or answer marks."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .fable_encoder import unit
from .guten import check

WRITERS = ("micro", "bekko")
PLANS = ("separate", "late", "local")
METHODS = tuple(k + "_" + p for k in WRITERS for p in PLANS)
LIMITS = {"micro": 512, "bekko": 2048}
SPECIAL = {"micro": (101, 102), "bekko": (2, 1)}
DIM = 384


@dataclass(frozen=True)
class Event:
    index: int
    tokens: list
    slices: tuple = ()

    @property
    def length(self):
        return len(self.tokens)


def ranges(n, limit):
    check(n > 0 and limit >= 3)
    count = (n + limit - 3) // (limit - 2)
    for i in range(count):
        yield i * n // count, (i + 1) * n // count


def split(k, piece, begin, end, size, regions=()):
    """Attach the boundary tokens after splitting. Region links omit these tokens."""
    for a, b in ranges(len(piece), size):
        spans = tuple(
            (j, 1 + max(a, u) - a, 1 + min(b, v) - a) for j, u, v in regions if u < b and v > a
        )
        yield Event(k, [begin, *piece[a:b], end], spans)


def locations(shelf, k, enc):
    """Use the last character, including offsets spanning leading spaces."""
    left, right = shelf.ptr[k : k + 2]
    off = np.asarray(enc.offsets, "i4")
    check(off.shape == (len(enc.ids), 2) and len(off) > 0)
    check((off[:, 0] >= 0).all() and (off[:, 1] <= len(shelf.chunks[k])).all())
    index = np.maximum(off[:, 1] - 1, off[:, 0])
    at = shelf.end[left:right].searchsorted(index, "right") + left
    at = np.minimum(at, right - 1)
    check((np.diff(at) >= 0).all())
    u = shelf.first[k]
    v = shelf.first[k + 1] if k + 1 < len(shelf.first) else len(shelf.lo)
    a = at.searchsorted(shelf.lo[u:v])
    b = at.searchsorted(shelf.hi[u:v])
    check((a < b).all() and a[0] == 0 and b[-1] == len(at))
    return list(zip(range(u, v), a.tolist(), b.tolist(), strict=True))


def plan(engine, texts, shelf=None):
    rows = engine.t.encode_batch(list(texts), add_special_tokens=False)
    check(len(texts) > 0 and len(rows) == len(texts))
    begin, end = SPECIAL[engine.name]
    events = []
    for k, enc in enumerate(rows):
        info = locations(shelf, k, enc) if shelf is not None else ()
        events.extend(split(k, enc.ids, begin, end, LIMITS[engine.name], info))
    return events


def pack(events, *, cap=4096, batch=32):
    order = sorted(range(len(events)), key=lambda i: events[i].length)
    i = 0
    while i < len(order):
        stop = min(i + batch, len(order))
        while stop > i and (stop - i) * events[order[stop - 1]].length > cap:
            stop -= 1
        check(stop > i)
        keep = order[i:stop]
        lengths = np.array([events[j].length for j in keep], "i4")
        x = np.zeros((len(keep), lengths[-1]), "i4")
        for j, u in enumerate(keep):
            x[j, : lengths[j]] = events[u].tokens
        yield keep, x, lengths
        i = stop


def masks(events, keep, width):
    """Each nonzero row specifies the part of a child covered in one model call."""
    size = max(len(events[u].slices) for u in keep)
    cut = np.zeros((len(keep), size, width), "f")
    loc, slots = [], []
    for j, u in enumerate(keep):
        e = events[u]
        for c, (k, a, b) in enumerate(e.slices):
            check(1 <= a < b < e.length)
            slots.append((j, c))
            loc.append(k)
            cut[j, c, a:b] = 1
    check(len(loc) and np.isfinite(cut).all())
    return cut, np.asarray(loc, "i4"), np.asarray(slots, "i4").T


def merge(events, vectors, count):
    """Weight equal-sized pieces by their actual content length."""
    check(len(events) == len(vectors))
    idx = np.array([e.index for e in events], "i4")
    counts = np.array([e.length - 2 for e in events], "d")
    check(
        len(idx)
        and idx[0] == 0
        and idx[-1] == count - 1
        and ((np.diff(idx) == 1) | (np.diff(idx) == 0)).all()
        and (counts > 0).all()
    )
    head = np.r_[0, 1 + np.flatnonzero(np.diff(idx))]
    z = np.add.reduceat(counts[:, None] * unit(vectors), head, axis=0)
    return unit(z).astype("f2")


def lift(shelf, child):
    """One integral over the piecewise-constant field of child directions."""
    w = (shelf.right - shelf.left).astype("d")[:, None]
    check(child.shape == (len(w), DIM) and (w > 0).all())
    return unit(np.add.reduceat(w * unit(child), shelf.first, axis=0)).astype("f2")


def encode(engine, texts, shelf=None):
    """If supplied, the shelf requests both full passage and late-pooled directions."""
    t0 = clock()
    events = plan(engine, texts, shelf)
    t1 = clock()
    count = len(texts)
    whole = np.empty((len(events), DIM), "f")
    small = np.zeros((len(shelf.lo), DIM), "d") if shelf is not None else None
    padded, batches, links = 0, 0, 0
    forward = 0.0
    late = 0.0
    for keep, x, lengths in pack(events):
        start = clock()
        states, means = engine.hidden(x, lengths)
        whole[keep] = means
        cut = clock()
        forward += cut - start
        if small is not None:
            mask, ids, (i, j) = masks(events, keep, x.shape[1])
            z = engine.regions(states, mask)[i, j]
            np.add.at(small, ids, z)
            links += len(ids)
            late += clock() - cut
        del states
        batches += 1
        padded += int(x.size)
    y = merge(events, whole, count)
    if small is not None:
        cut = clock()
        small = unit(small).astype("f2")
        late += clock() - cut
    elapsed = clock() - t0
    a = dict(
        count=count,
        chunks=len(events),
        peak=max(r.length for r in events),
        pieces=sum(r.length for r in events),
        padded=padded,
        batches=batches,
        links=links,
        tokenize=t1 - t0,
        forward=forward,
        extra=late,
        base=elapsed - late,
        seconds=elapsed,
    )
    check(a["chunks"] >= count and a["pieces"] <= padded and a["base"] >= forward)
    check(np.isfinite(y).all() and y.shape == (count, DIM))
    return y, small, a


def memory(archive, mode):
    check(mode in PLANS)
    return {
        "passage": archive["lift" if mode == "local" else "passage"],
        "child": archive["late" if mode == "late" else "child"],
    }


def write_book(engine, shelf, local_first=False):
    """The two independent calls allow a clean ablation of what is shared."""
    logs = {}
    z = {}
    for task in ("child", "passage") if local_first else ("passage", "child"):
        start = clock()
        if task == "child":
            texts = [shelf.local(k) for k in range(len(shelf.lo))]
            t = clock()
            z["child"], _, bill = encode(engine, texts)
            u = clock()
            z["lift"] = lift(shelf, z["child"])
            bill.update(layout=t - start, lift=clock() - u)
        else:
            z["passage"], z["late"], bill = encode(engine, shelf.chunks, shelf)
        logs[task] = bill
    stats = {k + "_" + t: v for k in ("passage", "child") for t, v in logs[k].items()}
    common = stats["child_base"] + stats["child_layout"]
    stats.update(
        local=common + stats["child_lift"],
        late=stats["passage_seconds"],
        separate=stats["passage_base"] + common,
        retained=z["child"].nbytes + z["passage"].nbytes,
    )
    return z, stats


def query(engine, questions):
    y, _, stats = encode(engine, questions)
    return y, dict(pieces=stats["pieces"], padded=stats["padded"])
