"""Attach evidence only to sealed decisions, keeping unresolved requests in scope."""

import numpy as np

from .book_roots import NODES, check
from .book_roots_read import MISS, PRIMARY, RAWDIRECT
from .novel_control_grade import eligible

LEVELS = np.array([1, 3, 8, 32], dtype="i")
POOL = {"primary": 1861, "all": 1953, "four": 480, "four_all": 509, "earlier": 406}
CONTROLS = tuple("sparse" + str(g) for g in NODES)


def cuts(data):
    masks = eligible(data)
    masks["earlier"] = np.isin(data["book"], [24, 27, 32, 41])
    for k, n in POOL.items():
        check(masks[k].sum() == n, k)
    return masks


def align(a, b):
    for k in ("book", "eligible", "required"):
        check(np.array_equal(a[k], b[k]), k)


def join(a, b):
    check(set(a) == set(b))
    align(a, b)
    out = {}
    for k, v in a.items():
        if k in ("labels", "groups"):
            out[k] = np.concatenate([v, b[k]])
        elif k in ("hits", "used", "count", "top"):
            out[k] = np.concatenate([v, b[k]], axis=1)
        else:
            check(np.array_equal(v, b[k]), k)
            out[k] = v
    check(len(set(out["labels"])) == len(out["labels"]))
    return out


def budget_check(data, legacy):
    align(data, legacy)
    for k in ("limit", "ceiling"):
        check(np.array_equal(data[k], legacy[k]), k)
    for name in RAWDIRECT[1:]:
        i = list(data["labels"]).index(name)
        j = list(legacy["labels"]).index(name + "_raw")
        for k in ("hits", "used", "count"):
            check(np.array_equal(data[k][:, i], legacy[k][:, j]), name, k)


def rank_one(target, orders, price):
    n, m = len(target.groups), target.count
    check(orders.shape == (n, 32) and 0 < m < MISS and price.shape == (m,))
    keep = orders != MISS
    check((orders[keep] < m).all() and (np.diff(keep.astype("i"), axis=1) <= 0).all())
    q, p = np.nonzero(keep)
    chosen = orders[q, p]
    offset = q * m + chosen
    check(len(np.unique(offset)) == len(offset))
    stage = np.full(n * m, len(LEVELS) + 1, "B")
    stage[offset] = np.searchsorted(LEVELS, p + 1) + 1
    counts = target.credited(stage[target.flat], len(LEVELS))
    check(
        (np.diff(counts.astype("i"), axis=1) >= 0).all()
        and (counts <= target.required[:, None]).all()
    )
    used = np.zeros(orders.shape, "i")
    used[q, p] = price[chosen]
    spent = np.cumsum(used, axis=1)[:, LEVELS - 1].astype("i")
    total = keep.cumsum(axis=1)[:, LEVELS - 1].astype("B")
    return counts, spent, total


def ranks(target, z, price):
    n = len(target.groups)
    order = z["orders"]
    check(order.shape == (len(z["labels"]), n, 32))
    found, used, count = zip(*(rank_one(target, r, price) for r in order), strict=True)
    return dict(
        book=np.full(n, target.book, "i"),
        eligible=target.eligible,
        required=target.required,
        labels=z["labels"],
        hits=np.stack(found, axis=1),
        used=np.stack(used, axis=1),
        count=np.stack(count, axis=1),
        top=np.sort(order[:, :, :3].transpose(1, 0, 2), axis=2),
    )


def any_in(target, answer):
    n = len(target.groups)
    check(answer.shape == (n, target.count))
    result = np.zeros(n, dtype=bool)
    np.logical_or.at(result, target.flat // target.count, answer.ravel()[target.flat] > 0)
    return result


def envelope(target, z, r):
    n = len(target.groups)
    labels = list(r["labels"])
    actual = r["hits"][:, :, 1] > 0
    grid = actual[:, [labels.index(g) for g in CONTROLS]].any(1)
    original = actual[:, labels.index(PRIMARY)]
    data = {k: r[k] for k in ("book", "required", "eligible")}
    data["explicit"] = grid
    for name in ("ideal", "loose"):
        safe = z[name + "_witness"]
        possible = z[name + "_possible"]
        low = any_in(target, safe)
        high = any_in(target, possible)
        check((low <= high).all() and (grid <= high).all())
        if name == "loose":
            check((original <= high).all())
        chosen = safe.ravel()[target.flat]
        bound = np.full(n, 2**30, dtype="i")
        np.minimum.at(bound, target.flat // target.count, np.where(chosen > 0, chosen, 2**30))
        bound = np.where(bound == 2**30, 0, bound)
        check(np.array_equal(bound > 0, low))
        data.update(
            {
                name + "_lower": low,
                name + "_upper": high,
                name + "_first": bound,
                name + "_sure": (safe > 0).sum(1).astype("i"),
                name + "_maybe": possible.sum(1).astype("i"),
            }
        )
    data["legacy"] = original
    data["legacy_union"] = original | grid
    data["span_union"] = np.any(
        actual[:, [labels.index(PRIMARY + s) for s in ("", "_s4", "_s16", "_s64")]], axis=1
    )
    check((data["ideal_upper"] <= data["loose_upper"]).all())
    return data
