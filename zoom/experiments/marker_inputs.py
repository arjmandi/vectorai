"""Reconstruct the first forecasts and coverage maps without reading any evaluation marks."""

import sys

import numpy as np

from experiments.clean_choose import comparisons
from src.clause_bert import prepare
from src.clause_data import CACHE, raw, read

AREA = CACHE / "windows"
FIELDS = ("shared", "lexical", "first", "one_new", "one_direct")


def book_inputs(b):
    docs = [{k: d[k] for k in ("text", "spans")} for d in raw(b.name)["documents"]]
    return docs


def coverage(b):
    work = prepare(book_inputs(b), b.keys, b.claims)
    n = len(work)
    k = len(b.keys)
    lower = np.full((b.ptr[-1], k), n, "i")
    upper = np.zeros_like(lower)
    count = np.zeros_like(lower)
    for i, r in enumerate(work):
        for _, marker in r.pack:
            if not (b.ptr[r.doc] <= marker < b.ptr[r.doc + 1]):
                raise ArithmeticError("Inconsistent marker ownership")
            lower[marker, r.topic] = min(i, lower[marker, r.topic])
            upper[marker, r.topic] = max(i + 1, upper[marker, r.topic])
            count[marker, r.topic] += 1
    if not (count > 0).all() or not np.array_equal(count, upper - lower):
        raise ArithmeticError("A marker is uncovered or has disjoint support")
    return dict(
        lower=lower,
        upper=upper,
        text=np.array([r.doc for r in work], "i"),
        topic=np.array([r.topic for r in work], "i"),
        tokens=np.array([len(r.ids) for r in work], "i"),
    )


def cache(stage):
    if stage not in ("dev", "test"):
        raise ValueError("Check evaluation stage")
    return AREA / f"prior-{stage}.npz"


def run(stage):
    AREA.mkdir(parents=True, exist_ok=True)
    b = read(stage)
    ready = coverage(b)
    print(
        stage,
        len(ready["text"]),
        np.bincount((ready["upper"] - ready["lower"]).ravel()),
        flush=True,
    )
    for name, p, polarity, _, _ in comparisons(b, stage, "first"):
        if name in FIELDS:
            ready[name] = p
            print(name, len(p), flush=True)
        if name == "one_new":
            ready["sign"] = polarity
        if all(name in ready for name in FIELDS):
            break
    if any(not np.isfinite(ready[k]).all() for k in FIELDS):
        raise ArithmeticError("Missing reports")
    np.savez(cache(stage), **ready)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
