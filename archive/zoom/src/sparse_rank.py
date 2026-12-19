"""Passage-specific proximity fields and weighted coverage from the same posting lists."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_rank import TOP, Rank, choose, credit, order, pack
from .guten_terms import Dictionary, solve
from .native import extension

WIDTHS = (12, 40, 120)
PRODUCT = tuple("power" + str(w) for w in WIDTHS)
BOX = tuple("flat" + str(w) for w in WIDTHS)
CONFIG = {"bag": (), "box": BOX, "product": PRODUCT, "both": PRODUCT + BOX, "pair": ("field",)}
METHODS = tuple(CONFIG)
SINGLES = ("bm25", "small", *PRODUCT, *BOX, "field")
LISTS = (*SINGLES, *METHODS)


@dataclass(frozen=True)
class Surface:
    score: dict
    place: dict
    count: np.ndarray

    def check(self, shelf):
        check(self.count.ndim == 2 and self.count.shape[1] == 4)
        check((self.count >= 0).all() and (self.count <= shelf.n).all())
        check(set(self.score) == {"bm25", "small", *self.place})
        check(self.score["bm25"].shape == (len(self.count), len(shelf.chunks)))
        for k, x in self.score.items():
            check(np.isfinite(x).all() and (x >= 0).all())
            if k != "bm25":
                check(x.shape == (len(self.count), len(shelf.left)))
            if k in self.place:
                y = self.place[k]
                check(y.shape == x.shape and np.all((shelf.left <= y) & (y < shelf.right)))
        return self


def args(shelf, raw):
    right, ptr, loc, w = raw
    # w^2 equals log((number of cores + 1)/(cores with this stem + 1/2)).
    return right, np.ascontiguousarray(shelf.ptr[1:], "i4"), ptr, loc, np.exp(w * w) * 0.25


def fields(shelf, postings, smooth=True, flat=True, dense=False):
    check(len(postings) > 0 and (smooth or flat))
    table = extension("sparse")
    values, positions, cost = zip(
        *(table.peaks(*args(shelf, row), smooth, flat, dense) for row in postings), strict=True
    )
    names = (PRODUCT if smooth else ()) + (BOX if flat else ())
    score = dict(zip(names, np.stack(values, axis=1), strict=True))
    place = dict(zip(names, np.stack(positions, axis=1), strict=True))
    return score, place, np.stack(cost)


def inputs(shelf, dictionary, questions, methods=METHODS, dense=False):
    check(len(questions) > 0 and len(methods) > 0 and set(methods) <= set(METHODS))
    requested = {k for name in methods for k in CONFIG[name]}
    score, place = {}, {}
    stats = np.zeros((len(questions), 4), "i8")
    if requested:
        postings = [dictionary.inputs(q) for q in questions]
        smooth = bool(requested.intersection(PRODUCT))
        flat = bool(requested.intersection(BOX))
        if smooth or flat:
            score, place, stats = fields(shelf, postings, smooth, flat, dense)
        if "field" in requested:
            a, p, _ = zip(*(solve(row, 1 if dense else 0) for row in postings), strict=True)
            score["field"], place["field"], place["single"] = (
                np.stack(a)[:, 0],
                np.stack(p)[:, 0],
                np.stack(p)[:, 1],
            )
            score["single"] = np.stack(a)[:, 1]
    score["bm25"], score["small"] = (
        np.stack(v) for v in zip(*(dictionary.lexical(q, shelf) for q in questions), strict=True)
    )
    return Surface(score, place, stats).check(shelf)


def positions(shelf, surface, mode):
    if mode == "bag":
        a = np.broadcast_to((shelf.left + shelf.right - 1) // 2, surface.score["small"].shape)
        return a, a
    main, other = {
        "box": ("flat40", "flat12"),
        "product": ("power40", "power12"),
        "both": ("power40", "flat40"),
        "pair": ("field", "single"),
    }[mode]
    return surface.place[main], surface.place[other]


def fusion(shelf, surface, mode):
    key = CONFIG[mode]
    local = {k: surface.score[k] for k in ("small", *key)}
    parent = {"bm25": surface.score["bm25"]}
    parent.update({k: shelf.aggregate(x) for k, x in local.items()})
    parent["fusion"] = sum(credit(v) for v in parent.values())
    local["mix"] = sum(credit(v) for v in local.values())
    local["rank"] = credit(local["mix"]) + credit(parent["fusion"])[:, shelf.parent]
    full = order(parent["fusion"])[:, :TOP].astype("i4")
    child = choose(parent["fusion"], local["rank"], full, shelf.parent)
    peak, locus = positions(shelf, surface, mode)
    a = pack(Rank(parent, local, child, full), shelf, dict(peak=peak, locus=locus))
    # No operation after selection needs a score for every passage.
    del a["fusion"]
    return a


def panels(shelf, surface):
    plans = {k: fusion(shelf, surface, k) for k in METHODS}
    labels = {}
    for k in SINGLES:
        a = surface.score[k]
        labels[k] = order(a if k == "bm25" else shelf.aggregate(a))[:, :TOP].astype("i4")
    labels.update({k: z["full"] for k, z in plans.items()})
    check(tuple(labels) == LISTS)
    return plans, np.stack(list(labels.values()), axis=1)


def combine(plans):
    """One position in a shared ungraded ledger for each distinct question and site."""
    check(tuple(plans) == METHODS)
    chosen = np.stack([v["ids"] for v in plans.values()], axis=1)
    n, m, d = chosen.shape
    check(n > 0 and d > 0)
    check((chosen >= 0).all() and (np.diff(np.sort(chosen, axis=2), axis=2) > 0).all())
    q = np.broadcast_to(np.arange(n, dtype="i4")[:, None, None], chosen.shape)
    pairs = np.column_stack([q.ravel(), chosen.ravel()])
    distinct, inverse = np.unique(pairs, axis=0, return_inverse=True)
    index = inverse.astype("i4").reshape(n, m, d)
    check(np.array_equal(distinct[index].reshape(-1, 2), pairs))
    return distinct[:, 0], distinct[:, 1], index


def rank(shelf, dictionary: Dictionary, questions, mode):
    return fusion(shelf, inputs(shelf, dictionary, questions, (mode,)), mode)
