"""Reproduce the book bootstrap independently of the models and private answers."""

import sys

import numpy as np

from src.jury_choose import METHODS as OLD
from src.lily_choose import EXTRA, METHODS, PRIMARY
from src.lily_grade import bootstrap
from src.lily_model import check
from src.velocity_store import check_seals

from .common import write
from .rooted_data import tab


def comparisons():
    yield PRIMARY, "earlier", OLD
    yield PRIMARY, "expanded", (*OLD, *EXTRA)
    for k in (
        "latest",
        "consensus",
        "single",
        "direct",
        "separate",
        "membership",
        "rank6",
        "oracle",
    ):
        yield PRIMARY, k, (k,)
    for k in ("rank6", "direct", "separate", "membership"):
        yield k, "earlier", OLD
        yield k, "latest", ("latest",)
    yield "rank6", "expanded", (*OLD, *EXTRA)
    for k in ("rank1", "rank2", "rank4", "membership", "direct"):
        yield "rank6", k, (k,)
    for k in METHODS:
        if "_keep" in k:
            base = k.split("_")[0]
            yield k, base, (base,)


def effects():
    rows = tab("lily_works")
    summaries = {(r["family"], r["method"], int(r["prefix"])): r for r in tab("lily_scores")}
    out = []
    for family, n, length in (("found", 1366, 3), ("given", 464, 4), ("book", 464, 4)):
        for t in range(1, length + 1):
            frame = [r for r in rows if r["family"] == family and int(r["prefix"]) == t]
            check(len(frame) == 19 * (len(OLD) + len(METHODS) + 1))
            books = None
            values = {}
            for k in (*OLD, *METHODS, "oracle"):
                data = sorted((r for r in frame if r["method"] == k), key=lambda a: int(a["book"]))
                group = np.repeat([int(r["book"]) for r in data], [int(r["n"]) for r in data])
                check(len(set(group)) == 19 and len(group) == n)
                if books is None:
                    books = group
                else:
                    check(np.array_equal(group, books))
                # Every resample takes a whole book. Repeat its within-book mean for its size.
                for field in ("f1", "em", "falls", "lost", "em_ever_lost", "ever_drop", "seconds"):
                    x = np.repeat(
                        [float(r[field]) / int(r["n"]) for r in data], [int(r["n"]) for r in data]
                    )
                    check(abs(x.mean() - float(summaries[family, k, t][field])) < 1e-10)
                    if field == "f1":
                        values[k] = x
            for z in bootstrap(books, values, comparisons()):
                out.append(dict(family=family, prefix=t, final=int(t == length), **z))
    return out


def main(mode):
    check_seals(
        "LILY-GRADE-CODE", "LILY-GRADED", "LILY-CHOOSE-CODE", "LILY-FIT", "JURY-CHOOSE-CODE"
    )
    rows = effects()
    check(mode in ("export", "verify"))
    if mode == "export":
        write("lily_effects", rows)
    for a, b in zip(rows, tab("lily_effects"), strict=True):
        check(a.keys() == b.keys())
        for k, x in a.items():
            if str(x) != b[k]:
                check(
                    isinstance(x, (float, np.floating))
                    and np.isclose(x, float(b[k]), rtol=1e-11, atol=1e-11)
                )
    print(mode, "verified", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
