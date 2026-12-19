"""Reconstruct the original analytic choice and the matched, independently searched alternatives."""

import numpy as np

from .corroborate import stem
from .guten import check
from .guten_encoder import similarities
from .guten_rank import TOP, choose, credit, order
from .guten_terms import STOP, TERM
from .native import extension

ARMS = ("original", "four", "additive", "gaussian175", "gaussian36")
BANDWIDTHS = (175, 36)
DIRECT = ("four", "gaussian175", "gaussian36")


def postings(dictionary, question):
    keys = {stem(t) for w in TERM.findall(question) if len(t := w.lower()) >= 2 and t not in STOP}
    return [
        dictionary.postings[k] for k in sorted(keys) if len(k) >= 2 and k in dictionary.postings
    ]


def arguments(dictionary, questions):
    rows = [postings(dictionary, q) for q in questions]
    ptr = np.cumsum([0, *map(len, rows)], dtype="i4")
    terms = [v for row in rows for v in row]
    sub = np.cumsum([0, *map(len, terms)], dtype="i4")
    loc = np.concatenate(terms) if terms else np.array([], "i4")
    return np.diff(dictionary.counts), dictionary.right, ptr, sub, loc


def positional(args, width):
    return extension("guten_plm").positional(*args, width, 1000.0)


def distance(dictionary, question):
    """Independent two-sided nearest distances on every potential maximizer."""
    right = dictionary.right
    hits = [np.unique(v) for v in postings(dictionary, question)]
    start = np.r_[0, right[:-1]]
    points = np.unique(np.concatenate([start, right - 1, *hits]))
    total = np.zeros(len(points))
    cross = np.zeros_like(total)
    for indices in hits:
        freq = len(np.unique(right.searchsorted(indices, side="right")))
        scale = np.sqrt(np.log((len(right) + 1) / (freq + 0.5)))
        j = np.searchsorted(indices, points)
        lo = indices[np.maximum(0, j - 1)]
        hi = indices[np.minimum(len(indices) - 1, j)]
        d = np.minimum(abs(points - lo), abs(hi - points))
        a = 18.0 / (18 + d)
        b = 72.0 / (72 + d)
        score = scale * (0.35 * a * a + 0.65 * b * b)
        cross += total * score
        total += score
    # Stable first maximum of every region. The ordering is by source position.
    part = points.searchsorted(start)
    regions = right.searchsorted(points, side="right")
    out = []
    for x in (total + cross, total):
        high = np.maximum.reduceat(x, part)
        loc = np.minimum.reduceat(np.where(x == high[regions], points, right[-1]), part)
        check(np.all((loc >= start) & (loc < right)))
        out.extend([high, loc])
    return tuple(out)


def common(shelf, bm, small, features):
    """Inputs contain no field observations."""
    passage, local = similarities(features)
    check(bm.shape == passage.shape and small.shape == local.shape)
    base = (
        credit(passage)
        + credit(bm)
        + credit(shelf.aggregate(small))
        + credit(shelf.aggregate(local))
    )
    return base, credit(local) + credit(small)


def shortlist(shelf, base, extra=None):
    """Apply exactly the same proposal rule to each arm's own scores."""
    long, short = base
    if extra is not None:
        check(extra.shape == short.shape and np.isfinite(extra).all())
        long = long + credit(shelf.aggregate(extra))
        short = short + credit(extra)
    main = order(long)[:, :TOP].astype("i4")
    full = credit(short) + credit(long)[:, shelf.parent]
    indices = choose(long, full, main, shelf.parent)
    return dict(fusion=long, full=main, ids=indices, parent=shelf.parent[indices])
