"""Replay paired comparisons over public numerical book totals only."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.cress_compare import study, summary
from src.cress_grade import CONDITIONS, load, selected
from src.guten import check
from src.tulip import ROOT
from src.velocity_store import check_seals

from .common import write
from .cress_matched import matched, names


def verify(action, tag, rows):
    key = "cress_" + tag
    if action == "export":
        write(key, rows)
    with (ROOT / "results" / (key + ".csv")).open() as f:
        for i, (ref, x) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
            check(ref.keys() == x.keys())
            for k, v in x.items():
                if ref[k] != str(v):
                    check(
                        np.isclose(
                            float(ref[k]), float(v), rtol=1.0e-10, atol=1.0e-8, equal_nan=True
                        ),
                        f"Changed {tag} {i} {k}",
                    )
    print("verified", tag, len(rows), flush=True)


def main(action):
    check(action in ("export", "replay"))
    check_seals(
        "CRESS-GRADE-PLAN",
        "CRESS-REPORT-CODE",
        "CRESS-FRONT-CODE",
        "CRESS-GRADE-CODE",
        "CRESS-MATCH-CODE",
        "CRESS-MATCHED",
        "CRESS-FINISH-CODE",
        "CRESS-ORDER-CODE",
        "AZALEA-REPORT-CODE",
        "POPPY-GRADED",
        "POPPY-DECISION-CODE",
        "THYME-BOOKS",
    )
    anchors = [int(t["index"]) for t in selected()]
    g = load("test")
    check(set(load("val").books).isdisjoint(g.books))
    data = matched(g, anchors[:3])
    q = []
    f = []
    c = []
    t = clock()
    verify(action, "summary", summary(g))
    for k in CONDITIONS:
        a, b, d = study(g, k, anchors, data, names())
        q.extend(a)
        f.extend(b)
        c.extend(d)
        print(k, len(a), len(b), len(d), round(clock() - t, 3), flush=True)
    verify(action, "paired", q)
    verify(action, "floors", f)
    verify(action, "cost", c)
    print("verified", action, round(clock() - t, 3))


if __name__ == "__main__":
    main(sys.argv[1])
