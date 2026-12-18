"""Recheck every submitted view against literal original passages and exact addresses."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_grade import META, evaluate
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.sycamore_display import PLANS, registered
from src.sycamore_fit import HOME
from src.sycamore_grade import COUNT, flags, select, verify_panel
from src.tulip import save
from src.tulip_grade import CHECKS, LABELS, diagnostics
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels


def location(split):
    return RESULTS / ("sycamore_" + split + "_books.npz")


def restore(split):
    with np.load(location(split)) as f:
        out = dict(f)
    # Replay the sealed policy independently of the neural prediction stack.
    if split == "test":
        check_seals("SYCAMORE-SELECTED")
        names = registered(table("sycamore_choice")[0]["policy"])
    else:
        names = registered(None)
    n = COUNT[split]
    check(out["books"].shape == (n,) and len(np.unique(out["books"])) == n)
    check(out["names"].tolist() == list(names) and out["labels"].tolist() == list(LABELS))
    check(out["checks"].tolist() == list(CHECKS))
    check(out["totals"].shape == (n, len(names), 3, len(LABELS)))
    check(out["certificates"].shape == (n, len(PLANS) + int(split == "test"), len(CHECKS)))
    check(out["losses"].shape == (n, len(names), 2))
    hits = out["totals"][..., 0]
    f = flags(names)
    check(
        np.all((hits >= 0) & (hits <= 30)) and (np.diff(hits[:, f["ordered"]], axis=2) >= 0).all()
    )
    check(not out["losses"][:, f["ordered"]].any())
    return out


def evaluate_split(split):
    from .sycamore_predict import open_views, selection

    chosen = selection(split)
    names = registered(chosen)
    ref = "train" if split == "pilot" else split
    meta = catalog(ref)[: COUNT[split]]
    ground = labels(ref)
    bounds = []
    data = []
    hits = []
    ids = []
    for m, r in zip(meta, table("sycamore_" + split + "_views"), strict=True):
        t = clock()
        views = open_views(split, m, r)
        shelf, marks, task = targets(m, ground)
        p, lost, ceil, checked = evaluate(shelf, marks, task, views, names)
        extra = diagnostics(shelf, views, names)
        data.append(verify_panel(names, views, p, lost, extra, ceil))
        hits.append(p[:, :, :, 0])
        ids.append(int(m["book"]))
        record = dict(book=m["book"], n=len(p), views=int(np.prod(p.shape[:3])), distinct=checked)
        for j, k in enumerate(("plain", "guard", "whole")):
            record.update({k + "_" + s: v for s, v in zip(META, ceil[:, j].sum(0), strict=True)})
        bounds.append(record)
        print(split, len(ids), m["book"], checked, round(clock() - t, 2), flush=True)
    records = {k: np.stack([r[k] for r in data]) for k in data[0]}
    records.update(
        books=np.asarray(ids),
        names=np.asarray(names),
        checks=np.asarray(CHECKS),
        labels=np.asarray(LABELS),
    )
    y = np.stack(hits)
    check(y.shape == (COUNT[split], 30, len(names), 3))
    check(np.array_equal(records["totals"][..., 0], y.sum(1)))
    sh = save(location(split), records)
    check(all(np.array_equal(records[k], v) for k, v in restore(split).items()))
    private = HOME / (split + "-scores.npz")
    key = save(private, dict(names=np.asarray(names), hits=y.astype("B"), books=np.array(ids)))
    memo = dict(
        public=sh,
        private=key,
        books=len(ids),
        requests=30 * len(ids),
        views=y.size,
        unique=sum(r["distinct"] for r in bounds),
        bytes=private.stat().st_size,
    )
    return memo, bounds, y


def run(split, action):
    check(split in COUNT and action in ("export", "verify"))
    base = (
        "SYCAMORE-DECISION-PLAN",
        "SYCAMORE-" + split.upper() + "-VIEWS",
        "SYCAMORE-GRADE",
        "SYCAMORE-GRADE-CODE",
        "SYCAMORE-FORECAST-CODE",
        "GUTEN-MATCH",
        "AZALEA-GRADE-CODE",
        "TULIP-GRADE-CODE",
    )
    check_seals(*base)
    if action == "verify":
        check_seals("SYCAMORE-" + split.upper() + "-GRADED")
    memo, bounds, y = evaluate_split(split)
    stem = "sycamore_" + split
    tables = {stem + "_record": [memo], stem + "_bounds": bounds}
    if split == "val":
        chosen = select(y.sum((0, 1)))
        tables["sycamore_choice"] = [chosen]
        print(chosen, flush=True)
    for k, rows in tables.items():
        if action == "export":
            write(k, rows)
        check(table(k) == [{t: str(v) for t, v in row.items()} for row in rows])
    print("verified", split, action, memo["views"], memo["unique"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
