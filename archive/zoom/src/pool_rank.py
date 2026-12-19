"""Use the earlier rank fusion, including exact term locations and the same ties."""

import numpy as np

from .guten import check
from .guten_rank import CANDIDATES, TOP, order, pack, rank
from .guten_terms import solve
from .pool import METHODS, PLANS, WRITERS, memory

EVIDENCE = ("dense", "densemax", "without", "fusion")
LISTS = tuple((k if z == "fusion" else k + "." + z) for k in METHODS for z in EVIDENCE)


def lexical(shelf, dictionary, questions):
    numbers, sites, _ = zip(*(solve(dictionary.inputs(q)) for q in questions), strict=True)
    s, t = (
        np.stack(v) for v in zip(*(dictionary.lexical(q, shelf) for q in questions), strict=True)
    )
    a, b = np.stack(numbers, axis=1)
    peak, locus = np.stack(sites, axis=1)
    return dict(
        word=a, alone=b, peak=peak, locus=locus, bm25=s, small=t, grid96=s, grid16=s, grid4=s
    )


def single(shelf, terms, vectors, questions):
    record = rank(shelf, terms, dict(**vectors, question=questions))
    for k in ("grid96", "grid16", "grid4"):
        del record.scores[k]
    data = pack(record, shelf, terms)
    # The uncut fusion score is not a reader input.
    del data["fusion"]
    return data, record.scores


def panels(shelf, terms, books):
    plans = {}
    orders = []
    for k in WRITERS:
        z = books[k]
        for mode in PLANS:
            key = k + "_" + mode
            a, r = single(shelf, terms, memory(z, mode), z["question"])
            plans[key] = a
            orders.extend(order(r[t])[:, :TOP] for t in EVIDENCE)
    check(tuple(plans) == METHODS and len(orders) == len(LISTS))
    return plans, np.stack(orders, axis=1).astype("i4")


def combine(plans):
    """Deduplicate only identical question and region pairs within one book."""
    check(tuple(plans) == METHODS)
    chosen = np.stack([a["ids"] for a in plans.values()], axis=1)
    n, m, d = chosen.shape
    check(
        n > 0
        and d == CANDIDATES
        and (chosen >= 0).all()
        and (np.diff(np.sort(chosen, axis=2), axis=2) > 0).all()
    )
    q = np.repeat(np.arange(n, dtype="i4"), m * d)
    keys = np.column_stack([q, chosen.ravel()])
    distinct, inverse = np.unique(keys, axis=0, return_inverse=True)
    indices = inverse.reshape(n, m, d).astype("i4")
    check(np.array_equal(distinct[indices].reshape(-1, 2), keys))
    return distinct[:, 0], distinct[:, 1], indices
