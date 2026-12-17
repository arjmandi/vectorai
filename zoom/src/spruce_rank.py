"""Exact ranks and question-specific posting data for the duration of one request batch."""

from dataclasses import dataclass

import numpy as np

from .corroborate import stem
from .guten import check
from .guten_encoder import similarities
from .guten_rank import CANDIDATES, TOP, take
from .guten_terms import STOP, TERM, solve
from .native import extension


def ranks(x):
    m = extension("spruce_rank")
    check(x.dtype in (np.float32, np.float64))
    value, order = (m.rank32 if x.dtype == np.float32 else m.rank64)(np.ascontiguousarray(x))
    return value.astype(x.dtype, copy=False), order


def penalty(counts, a, b):
    length = counts[b] - counts[a]
    return 1.2 * (0.25 + 0.75 * length / max(length.mean(), 1e-8))


def lookup(text, postings):
    keys = {}
    for raw in TERM.findall(text):
        t = raw.lower()
        k = stem(t)
        if k not in postings:
            continue
        keys[k] = keys.get(k, False) or (len(t) >= 2 and t not in STOP and len(k) >= 2)
    order = sorted(keys)
    return [postings[v] for v in order], np.array([keys[v] for v in order], "i4")


@dataclass(frozen=True)
class Search:
    terms: dict
    queries: list

    def clues(self, rows, spans, sizes):
        check(len(rows) == len(sizes) and (np.diff(rows) >= 0).all() and len(rows) > 0)
        check(rows[0] >= 0 and rows[-1] < len(self.queries))
        ext = extension("spruce_rank")
        split = np.r_[0, np.flatnonzero(np.diff(rows)) + 1, len(rows)]
        ptr = np.r_[0, np.cumsum(sizes)]
        check(ptr[-1] == len(spans))
        return np.concatenate(
            [
                ext.clues(
                    *self.queries[rows[i]][1:],
                    spans[ptr[i] : ptr[j]],
                    sizes[i:j].astype("i4", copy=False),
                )
                for i, j in zip(split[:-1], split[1:], strict=True)
            ]
        )


def lexical(shelf, dictionary, questions):
    check(len(questions) > 0)
    ext = extension("spruce_rank")
    ptr = shelf.ptr
    lo, hi, right = map(np.ascontiguousarray, (shelf.lo, shelf.hi, shelf.right))
    large = penalty(dictionary.counts, ptr[:-1], ptr[1:])
    small = penalty(dictionary.counts, lo, hi)
    scores = []
    saved = []
    parts = []
    for q in questions:
        a, b, offset, words, weights = ext.search(
            ptr, lo, hi, right, large, small, *lookup(q, dictionary.postings)
        )
        data = (right, offset, words, weights)
        vals, sites, _ = solve(data)
        scores.append((a, b))
        saved.append(data)
        parts.append((vals[0], vals[1], sites[0], sites[1]))
    a, b = map(np.stack, zip(*scores, strict=True))
    field, alone, peak, locus = map(np.stack, zip(*parts, strict=True))
    return Search(dict(bm25=a, small=b, word=field, alone=alone, peak=peak, locus=locus), saved)


def shortlist(parent_count, order, whole, addr):
    """Cover 20 parents, backfill in child order and retain the original ties."""
    n, m = order.shape
    check(m >= CANDIDATES and m == len(addr) and whole.shape == (n, TOP))
    parent = addr[order]
    offsets = np.broadcast_to(np.arange(m, dtype="i4"), (n, m))
    ix = np.full((n, parent_count), m, "i4")
    row = np.arange(n)[:, None]
    np.minimum.at(ix, (row, parent), offsets)
    keep = ix[row, whole]
    check((keep < m).all())
    chosen = np.zeros_like(order, bool)
    chosen[row, keep] = True
    # The first 32 sites must contain at least twelve free slots.
    mask = ~chosen[:, :CANDIDATES]
    chosen[:, :CANDIDATES] |= mask & (np.cumsum(mask, axis=1) <= CANDIDATES - TOP)
    return order[chosen].reshape(n, CANDIDATES)


def initial(shelf, terms, vectors, query):
    p, d = similarities(dict(**vectors, question=query))
    agg = shelf.aggregate
    wide = dict(
        bm25=terms["bm25"],
        dense=p,
        bm25max=agg(terms["small"]),
        densemax=agg(d),
        field=agg(terms["word"]),
        alone=agg(terms["alone"]),
    )
    local = dict(bm25=terms["small"], dense=d, field=terms["word"], alone=terms["alone"])
    ranks_w = {k: ranks(v)[0] for k, v in wide.items()}
    ranks_l = {k: ranks(v)[0] for k, v in local.items()}

    def credit(k):
        return 1 / (8 + ranks_w[k])

    wide["dual"] = credit("dense") + credit("bm25")
    wide["without"] = wide["dual"] + credit("bm25max") + credit("densemax")
    wide["fusion"] = wide["without"] + credit("field")
    for k in ("dual", "without"):
        ranks_w[k] = ranks(wide[k])[0]
    ranks_w["fusion"], order = ranks(wide["fusion"])
    whole = order[:, :TOP].copy()
    local["mix"] = sum(1 / (8 + ranks_l[k]) for k in ("dense", "bm25", "field"))
    ranks_l["mix"] = ranks(local["mix"])[0]
    local["rank"] = 1 / (8 + ranks_l["mix"]) + credit("fusion")[:, shelf.parent]
    ranks_l["rank"], choices = ranks(local["rank"])
    child = shortlist(p.shape[1], choices, whole, shelf.parent)
    parent = shelf.parent[child]
    slim = dict(
        ids=child,
        parent=parent,
        full=whole,
        left=shelf.left[child],
        right=shelf.right[child],
        lo=shelf.lo[child],
        hi=shelf.hi[child],
        start=shelf.ptr[parent],
        stop=shelf.ptr[parent + 1],
        peak=take(terms["peak"], child),
        locus=take(terms["locus"], child),
        fusion=wide["fusion"],
    )
    for kind, j, s, r in (("wide", parent, wide, ranks_w), ("local", child, local, ranks_l)):
        for k, x in s.items():
            name = kind + "_" + k
            slim[name] = take(x, j)
            slim[name + "_rank"] = take(r[k], j)
    return slim
