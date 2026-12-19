"""Evaluate the same location and ranking rules with and without local semantic fields."""

import numpy as np

from .guten import check
from .guten_rank import TOP, Rank, choose, credit, order, pack
from .radial import FLAT, WAVE, query
from .sparse_rank import inputs as lexical

KEYS = {"plain": (), "near": ("field",), "flat": ("field", *FLAT), "wave": ("field", *WAVE)}
METHODS = tuple(KEYS)
SINGLE = ("static", "local", *FLAT, *WAVE)
EXTRA = ("two", "dual", "hard", "soft")
LISTS = (*SINGLE, *EXTRA, *METHODS)


def inputs(shelf, dictionary, questions, fields=True):
    lexical_features = lexical(shelf, dictionary, questions, ("pair" if fields else "bag",))
    return dict(lexical_features.score), dict(lexical_features.place)


def fusion(shelf, score, place, mode):
    keys = KEYS[mode]
    local = {k: score[k] for k in ("small", "local", *keys)}
    parent = {k: score[k] for k in ("bm25", "static")}
    parent.update({k: shelf.aggregate(z) for k, z in local.items()})
    parent["fusion"] = sum(credit(z) for z in parent.values())
    local["mix"] = sum(credit(z) for z in local.values())
    local["rank"] = credit(local["mix"]) + credit(parent["fusion"])[:, shelf.parent]
    full = order(parent["fusion"])[:, :TOP].astype("i4")
    selected = choose(parent["fusion"], local["rank"], full, shelf.parent)
    if mode == "plain":
        peak = locus = np.broadcast_to((shelf.left + shelf.right - 1) // 2, score["local"].shape)
    else:
        peak = place["field"]
        locus = place[{"near": "single", "flat": FLAT[1], "wave": WAVE[1]}[mode]]
    s = pack(Rank(parent, local, selected, full), shelf, dict(peak=peak, locus=locus))
    del s["fusion"]
    return s


def panels(shelf, score, place):
    table = {
        k: score[k] if k in ("static", "bm25") else shelf.aggregate(score[k])
        for k in (*SINGLE, "bm25", "small")
    }
    c = {k: credit(x) for k, x in table.items()}
    ordered = {k: order(table[k])[:, :TOP] for k in SINGLE}
    two = c["static"] + c["local"]
    dual = c["static"] + c["bm25"]
    common = two + c["bm25"] + c["small"]
    extra = {
        "two": two,
        "dual": dual,
        "hard": common + sum(c[k] for k in FLAT),
        "soft": common + sum(c[k] for k in WAVE),
    }
    ordered.update({k: order(x)[:, :TOP] for k, x in extra.items()})
    plans = {k: fusion(shelf, score, place, k) for k in METHODS}
    ordered.update({k: z["full"] for k, z in plans.items()})
    check(tuple(ordered) == LISTS)
    return plans, np.stack(list(ordered.values()), axis=1).astype("i4")


def rank(model, mem, shelf, dictionary, questions, q, mode, projection=False):
    score, place = inputs(shelf, dictionary, questions, mode != "plain")
    need = mode in ("flat", "wave")
    if need or projection:
        z = query(model, mem.words, q)
    score.update(mem.project(shelf, z) if projection else mem.score(shelf, q))
    if need:
        f, p = mem.fields(shelf, z)
        score.update(f)
        place.update(p)
    return fusion(shelf, score, place, mode)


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
