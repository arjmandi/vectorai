"""Census of the fitting questions only, with no neural fit or new response data."""

import sys
from collections import Counter

import numpy as np

from src.azalea import shortlist
from src.azalea_scope import Guard
from src.guten import WIDTHS, Shelf, check
from src.guten_clauses import Library
from src.hazel import read_file
from src.hazel_measure import inputs
from src.sumac_data import table
from src.sycamore import Score, explicit
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write
from .guten_capture import load
from .guten_data import catalog
from .guten_data import inputs as read
from .guten_enroll import stored, target_file


def close(g, t):
    return np.column_stack((g.left[t[:, 0]], g.right[t[:, 1]]))


def compare(book, t, goal, rng):
    n = len(t)
    z = rng.normal(size=n)
    direction = rng.normal(size=n)
    target = np.exp(-np.abs(goal - t).sum(1) / 12.0)
    target /= target.sum()
    s = Score([n], target, t, goal, weight=3.0)
    _, __, grad, p = s.evaluate(z)

    def loss(a):
        ce, field, *_ = s.evaluate(z + a * direction)
        return ce + 3 * field

    err = abs(grad @ direction - (loss(2.0e-5) - loss(-2.0e-5)) / 4.0e-5)
    check(err < 1.0e-6)
    for w, f in zip(WIDTHS, s.fields, strict=True):
        a, b = f.evaluate(p, True)
        x, y = explicit([n], t, goal, w, p)
        diff = np.max(abs(b - y))
        check(abs(a - x) < 1.0e-8 and diff < 1.0e-7)
        lo = min(t[:, 0].min(), goal[0, 0])
        hi = max(t[:, 1].max(), goal[0, 1])
        yield dict(
            book=book,
            w=w,
            intervals=n,
            origins=hi - lo + w + 1,
            segments=len(f.weight),
            active=f.active,
            score=a,
            value_gap=abs(x - a),
            gradient_gap=diff,
            logit_gap=err,
        )


def census(m, r, c, rng):
    check(
        m["book"] == r["book"] == c["book"]
        and m["input"] == r["input"]
        and digest(target_file(m)) == c["sha"]
    )
    rows = read_file(m["book"], r["sha"])
    labels = stored(m)
    d = load(m)[1]
    sel = shortlist(d)
    shelf = Shelf.build(read(m).chunks)
    g = Guard.from_shelf(shelf)
    library = Library.build(shelf)
    totals = Counter(n=0)
    checks = []
    lengths = []
    for i, (query, mark) in enumerate(zip(rows, labels.spans, strict=True)):
        totals["n"] += 1
        check(len(mark) <= 1)
        if not mark:
            continue
        ((a, b, pg),) = mark
        lengths.append(b - a)
        pieces = query[1]
        left = any(p == pg and u <= a < v for p, u, v, *_ in pieces)
        right = any(p == pg and u < b <= v for p, u, v, *_ in pieces)
        full = any(p == pg and u <= a < b <= v for p, u, v, *_ in pieces)
        start = g.bounds[g.sentence[a]] == a
        stop = g.bounds[g.sentence[b - 1] + 1] == b
        mid = (a + b - 1) * 0.5
        col = (d["left"][i] <= mid) & (mid < d["right"][i])
        check(col.sum() <= 1)
        totals.update(
            marks=1,
            words=b - a,
            begin=int(left),
            end=int(right),
            both=int(left and right),
            full=int(full),
            sentence_begin=int(start),
            sentence_end=int(stop),
            sentence_both=int(start and stop),
            midpoint=int(col.any()),
            measured_mid=int(col[sel[i]].any()),
        )
        goal = close(g, np.array([[a, b]]))
        ids = d["ids"][i]
        j, t, _ = library.sample(ids)
        h = close(g, t)
        cover = (h[:, 0] <= a) & (h[:, 1] >= b)
        totals["covered"] += int(cover.any())
        totals["exact"] += int(((t[:, 0] == a) & (t[:, 1] == b)).any())
        for w in WIDTHS:
            feasible = h[:, 1] - h[:, 0] <= w
            totals["guard_" + str(w)] += int(goal[0, 1] - goal[0, 0] <= w)
            totals["atom_" + str(w)] += int((cover & feasible).any())
            totals["mid_" + str(w)] += int((cover & feasible & col[j]).any())
            totals["observed_" + str(w)] += int((cover & feasible & np.isin(j, sel[i])).any())
        if not checks and col.any():
            checks = list(compare(m["book"], h[col[j]], goal, rng))
    check(totals["n"] == 30 and totals["midpoint"] == int(c["midpoint"]) and len(checks) == 3)
    return dict(book=m["book"], **totals), checks, lengths


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "SYCAMORE-PLAN",
        "SYCAMORE-CORE",
        "SYCAMORE-CHECK-PLAN",
        "SYCAMORE-CHECK-CODE",
        "HAZEL-TRAIN-INPUTS",
        "GUTEN-LEARNING",
        "GUTEN-MATCH",
        "GUTEN-CLAUSES",
        "GUTEN-OBSERVATIONS",
    )
    records = []
    comparisons = []
    widths = []
    rng = np.random.default_rng(411475)
    for m, r, c in zip(catalog("train"), inputs("train"), table("guten_learning"), strict=True):
        row, probe, w = census(m, r, c, rng)
        widths.extend(w)
        records.append(row)
        comparisons.extend(probe)
        print(action, len(records), m["book"], len(widths), flush=True)
    total = {k: sum(r[k] for r in records) for k in records[0] if k != "book"}
    check(
        (total["n"], total["marks"], total["begin"], total["end"], total["full"])
        == (720, 583, 520, 497, 487)
    )
    check(np.median(widths) == 32 and total["sentence_both"] == 396)
    print(total, flush=True)
    for key, rows in [("sycamore_supply", records), ("sycamore_probe", comparisons)]:
        if action == "export":
            write(key, rows)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", key, len(rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
