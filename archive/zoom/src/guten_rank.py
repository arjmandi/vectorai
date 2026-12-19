"""Zero-shot book ranking. Each row is an independent query."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from .guten import check
from .guten_encoder import similarities

TOP = 20
CANDIDATES = 32
BASE = (
    "bm25",
    "dense",
    "bm25max",
    "densemax",
    "field",
    "alone",
    "grid96",
    "grid16",
    "grid4",
    "dual",
    "without",
    "fusion",
)
JOINT = ("cross", "modern", "whole", "margin", "raw", "cheap", "without_reader", "all")
DIRECT = ("cross", "modern", "whole", "margin", "raw")


def order(scores):
    check(scores.ndim == 2 and np.isfinite(scores).all())
    return np.argsort(-scores, axis=1, kind="stable")


def take(scores, addr):
    check(scores.ndim == addr.ndim == 2 and len(scores) == len(addr) and addr.dtype.kind in "iu")
    return np.take_along_axis(scores, addr, axis=1)


def credit(scores, k=8):
    check(
        k >= 0 and scores.ndim == 2 and not np.isnan(scores).any() and not np.isposinf(scores).any()
    )
    z = rankdata(-scores, axis=1, method="average")
    return np.where(np.isfinite(scores), 1 / (k + z), 0.0)


@dataclass
class Rank:
    scores: dict
    local: dict
    shortlist: np.ndarray
    whole: np.ndarray

    def labels(self):
        return {k: order(self.scores[k])[:, :TOP] for k in BASE}


def choose(parent, local, whole, addr):
    """Cover 20 distinct parents, then backfill all remaining slots and restore rank order."""
    check(whole.shape == (len(parent), TOP) and len(addr) >= CANDIDATES)
    best = order(local)
    sel = np.empty((len(parent), CANDIDATES), dtype="i4")
    for j in range(len(parent)):
        ix = np.full(parent.shape[1], len(addr), dtype="i4")
        np.minimum.at(ix, addr[best[j]], np.arange(len(addr), dtype="i4"))
        chosen = np.zeros(len(addr), bool)
        selected = ix[whole[j]]
        check((selected < len(addr)).all() and len(set(selected)) == TOP)
        chosen[selected] = True
        chosen[np.flatnonzero(~chosen)[: CANDIDATES - TOP]] = True
        sel[j] = best[j, chosen]
        check(set(whole[j]).issubset(set(addr[sel[j]])))
    return sel


def rank(shelf, terms, vectors):
    p, d = similarities(vectors)
    check(p.shape == terms["bm25"].shape and d.shape == terms["word"].shape)
    agg = shelf.aggregate
    scores = dict(
        bm25=terms["bm25"],
        dense=p,
        bm25max=agg(terms["small"]),
        densemax=agg(d),
        field=agg(terms["word"]),
        alone=agg(terms["alone"]),
        **{k: terms[k] for k in ("grid96", "grid16", "grid4")},
    )
    scores["dual"] = credit(p) + credit(scores["bm25"])
    scores["without"] = scores["dual"] + credit(scores["bm25max"]) + credit(scores["densemax"])
    scores["fusion"] = scores["without"] + credit(scores["field"])
    check(tuple(scores) == BASE and p.shape[1] >= TOP)
    local = dict(bm25=terms["small"], dense=d, field=terms["word"], alone=terms["alone"])
    local["mix"] = credit(d) + credit(local["bm25"]) + credit(local["field"])
    local["rank"] = credit(local["mix"]) + credit(scores["fusion"])[:, shelf.parent]
    whole = order(scores["fusion"])[:, :TOP].astype("i4")
    short = choose(scores["fusion"], local["rank"], whole, shelf.parent)
    return Rank(scores, local, short, whole)


def collapse(idx, values, shape):
    check(idx.shape == values.shape and np.isfinite(values).all() and idx.dtype.kind in "iu")
    check(len(idx) == shape[0] and np.all((idx >= 0) & (idx < shape[1])))
    out = np.full(shape, -np.inf)
    np.maximum.at(out, (np.arange(len(idx))[:, None], idx), values)
    check((np.isfinite(out).sum(axis=1) >= TOP).all())
    return out


def fuse(initial, parents, whole, observed):
    check(initial.ndim == 2 and np.isfinite(initial).all())
    check(set(observed) == set(DIRECT))
    check(parents.shape == (len(initial), CANDIDATES) and whole.shape == (len(initial), TOP))
    observed = {
        k: collapse(whole if k == "whole" else parents, observed[k], initial.shape) for k in DIRECT
    }
    terms = {k: credit(x, k=4) for k, x in observed.items()}
    old = credit(initial, k=4)
    joint = old + terms["cross"] + terms["modern"] + terms["whole"]
    scores = dict(
        **observed,
        cheap=old + terms["cross"] + terms["margin"],
        without_reader=joint,
        all=joint + terms["margin"],
    )
    # All observed sets have at least 20 distinct elements, so unscored
    # documents never enter the standalone lists at the reported cutoffs.
    out = {}
    for k in JOINT:
        s = scores[k]
        seen = np.isfinite(s)
        ids = order(np.where(seen, s, -np.finfo(float).max))[:, :TOP]
        check(take(seen, ids).all())
        out[k] = ids
    return out


def pack(rank, shelf, terms):
    """Retain information available before any joint inference."""
    child = rank.shortlist
    parent = shelf.parent[child]
    slim = dict(
        ids=child,
        parent=parent,
        full=rank.whole,
        left=shelf.left[child],
        right=shelf.right[child],
        lo=shelf.lo[child],
        hi=shelf.hi[child],
        start=shelf.ptr[parent],
        stop=shelf.ptr[parent + 1],
        peak=take(terms["peak"], child),
        locus=take(terms["locus"], child),
        fusion=rank.scores["fusion"],
    )
    for kind, j, s in (("wide", parent, rank.scores), ("local", child, rank.local)):
        for k, x in s.items():
            name = kind + "_" + k
            slim[name] = take(x, j)
            slim[name + "_rank"] = take(rankdata(-x, axis=1, method="average"), j)
    return slim
