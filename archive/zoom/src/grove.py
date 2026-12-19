"""Integrate a field of contextual piece slopes at fractional word coordinates."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .fable_encoder import unit
from .guten import check
from .pool import DIM, LIMITS, SPECIAL, locations, masks, merge, pack, plan, split

MODEL = "bekko"
SOURCE = MODEL + "_late"
SCALES = (1, 2, 4, 8)
CELLS = SCALES[-1]


@dataclass(frozen=True)
class Piece:
    """Membership of content pieces of one call in the fine cells."""

    start: int
    count: int
    row: np.ndarray
    column: np.ndarray
    value: np.ndarray


def memberships(shelf, k, enc):
    """Last-character assignment, identical to the regional writer."""
    begin, end = shelf.ptr[k : k + 2]
    off = np.asarray(enc.offsets, "i4")
    pos = np.maximum(off[:, 1] - 1, off[:, 0])
    at = np.minimum(begin + shelf.end[begin:end].searchsorted(pos, "right"), end - 1)
    check(len(at) and (np.diff(at) >= 0).all() and (at >= begin).all())
    return at


def partition(shelf, at):
    """A token contributes to every subcell its assigned word intersects."""
    check(len(at) and (np.diff(at) >= 0).all() and at[0] >= 0 and at[-1] < shelf.n)
    c = shelf.right.searchsorted(at, "right")
    w = shelf.right[c] - shelf.left[c]
    a = CELLS * (at - shelf.left[c])
    b = a + CELLS
    lo = a // w
    hi = (b - 1) // w
    check((lo >= 0).all() and (hi < CELLS).all() and (lo <= hi).all())
    n = hi + 1 - lo
    i = np.repeat(np.arange(len(n)), n)
    j = lo[i] + np.arange(len(i)) - (np.cumsum(n) - n)[i]
    value = np.minimum(b[i], w[i] * (j + 1)) - np.maximum(a[i], w[i] * j)
    row = CELLS * c[i] + j
    start = int(row.min())
    count = int(row.max()) + 1 - start
    check((value > 0).all() and (np.bincount(i, weights=value) == CELLS).all())
    return Piece(
        start, count, (row - start).astype("i4"), (i + 1).astype("i4"), value.astype("f") / CELLS
    )


def layout(engine, shelf):
    check(engine.name == MODEL)
    encodings = engine.t.encode_batch(list(shelf.chunks), add_special_tokens=False)
    events, links = [], []
    for k, item in enumerate(encodings):
        spans = locations(shelf, k, item)
        at = memberships(shelf, k, item)
        pos = 0
        for e in split(k, item.ids, *SPECIAL[MODEL], LIMITS[MODEL], spans):
            stop = pos + e.length - 2
            events.append(e)
            links.append(partition(shelf, at[pos:stop]))
            pos = stop
        check(pos == len(at))
    return events, links


def grid(links, keep, width):
    out = np.zeros((len(keep), max(links[k].count for k in keep), width), "f")
    ids, a, b = [], [], []
    for i, k in enumerate(keep):
        e = links[k]
        out[i, e.row, e.column] = e.value
        u = np.arange(e.count)
        ids.append(e.start + u)
        a.append(np.full(e.count, i))
        b.append(u)
    return out, np.concatenate(ids), (np.concatenate(a), np.concatenate(b))


def normalized(sums, child, r):
    """Coarser directions use unnormalized integrals, not the sum of unit directions."""
    check(r in SCALES and sums.shape == (len(child), CELLS, DIM))
    m = sums.reshape(len(child), r, CELLS // r, DIM).sum(2).astype("f")
    empty = np.linalg.norm(m, axis=-1) <= 1e-10
    if empty.any():
        i, j = np.nonzero(empty)
        m[i, j] = child[i]
    return unit(m).astype("f2"), int(empty.sum())


def write_book(engine, shelf):
    """No question, reference answer or index of selected regions is used here."""
    start = clock()
    events, links = layout(engine, shelf)
    t = clock()
    whole = np.empty((len(events), DIM), "f")
    child = np.zeros((len(shelf.lo), DIM), "d")
    cells = np.zeros((len(child) * CELLS, DIM), "d")
    padded = batches = 0
    forward = local = detail = 0.0
    for keep, x, lengths in pack(events):
        u = clock()
        states, means = engine.hidden(x, lengths)
        whole[keep] = means
        v = clock()
        forward += v - u
        mask, ids, (i, j) = masks(events, keep, x.shape[1])
        np.add.at(child, ids, engine.regions(states, mask)[i, j])
        w = clock()
        local += w - v
        cut, ids, (i, j) = grid(links, keep, x.shape[1])
        np.add.at(cells, ids, engine.regions(states, cut)[i, j])
        detail += clock() - w
        del states
        batches += 1
        padded += int(x.size)
    passage = merge(events, whole, len(shelf.chunks))
    child = unit(child).astype("f2")
    cells = cells.reshape(len(child), CELLS, DIM)
    check(np.isfinite(cells).all())
    elapsed = clock() - start
    return (
        dict(passage=passage, child=child),
        cells,
        dict(
            chunks=len(events),
            pieces=sum(e.length for e in events),
            padded=padded,
            batches=batches,
            layout=t - start,
            forward=forward,
            local=local,
            detail=detail,
            seconds=elapsed,
        ),
    )


@dataclass(frozen=True)
class Request:
    pooled: np.ndarray
    tokens: np.ndarray
    count: np.ndarray


def encode_query(engine, questions):
    t = clock()
    check(engine.name == MODEL)
    events = plan(engine, questions)
    whole = np.empty((len(events), DIM), "f")
    pieces = [None] * len(events)
    padded = 0
    for keep, x, lengths in pack(events):
        states, means = engine.hidden(x, lengths)
        whole[keep] = means
        hidden = np.asarray(states).astype("f")
        for i, k in enumerate(keep):
            pieces[k] = hidden[i, 1 : lengths[i] - 1]
        padded += int(x.size)
    pooled = merge(events, whole, len(questions))
    how = np.bincount([e.index for e in events], weights=[e.length - 2 for e in events]).astype(
        "i4"
    )
    tokens = np.zeros((len(pooled), how.max(), DIM), "f")
    idx = np.zeros_like(how)
    for entry, states in zip(events, pieces, strict=True):
        i = entry.index
        tokens[i, idx[i] : idx[i] + len(states)] = unit(states)
        idx[i] += len(states)
    check(np.array_equal(idx, how) and (how > 0).all())
    return Request(pooled, tokens, how), dict(
        pieces=sum(e.length for e in events), padded=padded, seconds=clock() - t
    )
