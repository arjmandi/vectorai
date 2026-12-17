"""A cheaper first lookup with a complete restart on any inconclusive description."""

from itertools import product

import numpy as np

from .glide import EARLY, GATES, choices, decode, encode, field, route
from .glimpse_policy import LAST
from .portrait import ensure

METHODS = ("history", "simple", "counts", "positions", "order")
VIEWS = ("p95", "p75", "p50", "content", "both", "all")
MENU = tuple(product(METHODS, VIEWS))
RATE = dict(zip(METHODS, (1, 1, 5, 7, 7), strict=True))
SCORE = dict(zip(METHODS, (5, 5, 28, 60, 60), strict=True))


def visible(book, view):
    n = np.diff(book.ptr)
    # The same stem can have both stop and content spellings in different chapters.
    stop = np.logical_and.reduceat(book.data[:, 8] == 1, book.ptr[:-1])
    if view == "content":
        return ~stop
    if view == "both":
        return ~stop & (100 * n <= 75 * book.n)
    if view == "all":
        return n > 0
    ensure(view in VIEWS)
    return 100 * n <= int(view[1:]) * book.n


def apply(first, full, family, chapters, limits):
    """Charge both passes. A skipped checkpoint processes no new terms."""
    q = len(chapters)
    i = np.arange(q)
    end, slot, checks = route(first, limits)
    done = slot == LAST
    active = (
        (first["terminal"][:, :LAST] == 0) & np.isfinite(limits) & (np.arange(LAST) <= end[:, None])
    )
    ensure(np.array_equal(checks, active.sum(1)))
    seen = np.where(active, np.arange(LAST), -1).max(1)
    cheap = np.where(seen < 0, 0, first["postings"][i, seen])
    late = np.where(done, full["postings"][:, -1], 0)
    words = full["words"][i, end]
    cost = (
        250
        + 50 * words
        + RATE[family] * cheap
        + SCORE[family] * chapters * checks
        + RATE["order"] * late
        + SCORE["order"] * chapters * done
    )
    return dict(
        model=slot,
        checks=checks,
        early=~done,
        words=words,
        cheap=cheap,
        late=late,
        seen=seen,
        ns=cost,
        **{
            k: np.where(done, full[k][:, -1], first[k][i, slot])
            for k in ("top", "hit", "rr", "winner", "gap")
        },
    )


def extra(first, full, family, chapters, gates):
    """All matching and scoring work by range addition, including the terminal fallback."""
    c = np.asarray(gates, float)
    b = len(c)
    shape = (b + 1,) * LAST
    axis = (b + 1) ** np.arange(LAST - 1, -1, -1)
    corner = np.array(list(product((0, 1), repeat=LAST)), dtype=int)
    sign = 1 - 2 * (corner.sum(1) % 2)
    diff = np.zeros((b + 1) ** LAST, dtype=np.int64)
    r = np.searchsorted(c, first["gap"][:, :LAST], side="right")
    final = first["terminal"].argmax(1)
    fee = full["postings"][:, -1] * RATE["order"] + chapters * SCORE["order"]

    def add(lo, hi, value):
        ix = ((hi - lo) * axis) @ corner.T + (lo @ axis)[:, None]
        np.add.at(diff, ix, value[:, None] * sign)

    for k in EARLY:
        idx = np.flatnonzero(k < final)
        if not len(idx):
            continue
        lo = np.zeros((len(idx), LAST), int)
        hi = np.full_like(lo, b)
        lo[:, :k] = r[idx, :k]
        # Once the early answer is accepted, the terminal pass is not owed.
        hi[:, k] = r[idx, k]
        add(lo, hi, -fee[idx])
        # Every reached, enabled, live checkpoint scores all chapters.
        hi[:, k] = b - 1
        add(lo, hi, chapters[idx] * SCORE[family])
        hi[:, k] = b
        # The k-th increment is owed if any live check remains enabled.
        bill = first["postings"][idx, k].copy()
        if k:
            bill -= first["postings"][idx, k - 1]
        bill *= RATE[family]
        add(lo, hi, bill)
        cols = np.arange(LAST)
        lo[(k <= cols) & (cols < final[idx, None])] = b - 1
        add(lo, hi, -bill)
    x = diff.reshape(shape)
    for k in EARLY:
        np.cumsum(x, axis=k, out=x)
    return x[(slice(None, -1),) * LAST].ravel() + fee.sum()


def grid(panel, first, full, family, chapters, gates=GATES):
    ensure(chapters.shape == (panel.q,) and (chapters >= 2).all())
    ensure(np.array_equal(first["words"], full["words"]))
    top = first["top"].copy()
    top[:, -1] = full["top"][:, -1]
    d = field(panel, {**first, "top": top}, gates)
    work = extra(first, full, family, chapters, gates)
    return np.column_stack((d, 250 * panel.q + 50 * d[:, -2] + work))


def band(f):
    return int(f > 0.40) + int(f > 0.50)


def optimize(panel, first, full, family, chapters, gates=GATES):
    values = grid(panel, first, full, family, chapters, gates)
    delta = values[:, :-3]
    words, checks, cost = values[:, -3:].astype(np.int64).T
    gain = delta.mean(1)
    low = gain - 1.96 * delta.std(1, ddof=1) / np.sqrt(panel.books)
    ok = (gain >= -0.0025 - 1e-12) & (low >= -0.01 - 1e-12)
    total = full["words"][:, -1].sum()
    frac = words / total
    ids = np.flatnonzero(ok)
    ensure(len(ids))
    order = np.lexsort(
        (
            ids,
            -gain[ids].round(12),
            -low[ids].round(12),
            words[ids],
            cost[ids],
            (frac[ids] > 0.5).astype(int) + (frac[ids] > 0.4),
        )
    )
    winner = ids[order[0]]
    gates = encode(np.array(gates)[choices(gates)[winner]])
    result = apply(first, full, family, chapters, decode(gates))
    ensure(
        all(
            t[winner] == result[k].sum()
            for t, k in ((words, "words"), (checks, "checks"), (cost, "ns"))
        )
    )
    ensure(
        np.max(abs(delta[winner] - panel.weights @ (result["top"] - full["top"][:, -1]))) < 1e-10
    )
    return dict(
        index=int(winner),
        gates=gates,
        ns=int(cost[winner]),
        checks=int(checks[winner]),
        words=int(words[winner]),
        fraction=frac[winner],
        delta=gain[winner],
        low=low[winner],
        schedules=len(cost),
        qualified=len(ids),
        band=band(frac[winner]),
    )


def select(rows):
    ensure([(a["method"], a["view"]) for a in rows] == list(MENU))

    def key(r):
        return (
            r["band"],
            r["ns"],
            r["words"],
            -round(r["low"], 12),
            -round(r["delta"], 12),
            r["index"],
        )

    return (
        min(rows, key=key),
        min((r for r in rows if r["method"] == "order" and r["view"] != "all"), key=key),
    )
