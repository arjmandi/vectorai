"""Replay the three nested displays or the released passage-level evidence counts."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.lilac import SPLITS
from src.sumac_data import table
from src.thistle_panel import OBSERVERS, evaluate, report
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def results(key, rows, action):
    name = "thistle_" + key
    if action == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in r.items()} for r in rows])
    print("verified", name, len(rows), flush=True)


def votes():
    from .lavender_fit import archive

    choices = table("lavender_dev_choice")
    models, x = archive("test")
    sel = []
    for observer in OBSERVERS:
        (r,) = [z for z in choices if z["group"] == observer]
        j = int(r["index"])
        check(models[j].name == r["name"] and models[j].family == "blank")
        sel.append(j)
    return x[:, :, sel]


def previous(summary, pairs):
    choices = {k["group"]: k["name"] for k in table("lavender_dev_choice")}
    earlier = {(t["name"], t["width"]): int(t["available"]) for t in table("lavender_summary")}
    seen = 0
    for r in summary:
        if r["part"] == "test" and r["outcome"] in OBSERVERS:
            check(earlier[choices[r["outcome"]], str(r["width"])] == r["hits"])
            seen += 1
    check(seen == 8)
    base = {
        (t["target"], int(t["width"]), t["edit"], int(t["should_change"])): t
        for t in table("lavender_changes")
    }
    seen = 0
    for t in pairs:
        if t["part"] == "test" and t["reader"] in OBSERVERS and t["exposure"] == "all":
            r = base[t["reader"], t["width"], t["edit"], t["different"]]
            check(int(r["n"]) == t["n"] and int(r[t["outcome"]]) == t["hits"])
            seen += 1
    check(seen == 144)


def regenerate(part, action):
    from .bluebell_views import inspect
    from .lilac_inputs import dataset, requests

    src = requests(part)
    old = [t for t in table("bluebell_views") if t["part"] == part]
    check(old == [{k: str(v) for k, v in r.items()} for r in inspect(part, src)])
    y = votes() if part == "test" else None
    bounds, hist, measure = evaluate(dataset(part), src, part, y)
    print("checked", part, len(src), len(measure["counts"]), flush=True)
    file = RESULTS / f"thistle_{part}.npz"
    if action == "export":
        save(file, measure)
    with np.load(file) as data:
        check(
            set(data) == set(measure)
            and all(np.array_equal(data[t], v) for t, v in measure.items())
        )
    return bounds, hist


def run(action):
    check(action in ("export", "verify", "replay"))
    check_seals(
        "THISTLE-PLAN",
        "THISTLE-CORE",
        "THISTLE-CODE",
        "BLUEBELL-VIEWS",
        "BLUEBELL-VIEWS-CODE",
        "LAVENDER-GRADED",
        "LAVENDER-DEV-VOTES",
        "LAVENDER-TEST-VOTES",
        "LILAC-INPUTS",
        "AZALEA-SCOPE-CODE",
        "LAVENDER-FIT-CODE",
    )
    if action != "export":
        check_seals("THISTLE-TABLES")
    b, h, s, p = [], [], [], []
    for part in SPLITS:
        if action != "replay":
            bounds, hist = regenerate(part, action)
            b.extend(bounds)
            h.extend(hist)
        with np.load(RESULTS / f"thistle_{part}.npz") as f:
            a, r = report(f["counts"], f["events"], part)
        s.extend(a)
        p.extend(r)
    previous(s, p)
    results("summary", s, action)
    results("edits", p, action)
    if action != "replay":
        results("ceiling", b, action)
        results("budget", h, action)


if __name__ == "__main__":
    run(*sys.argv[1:])
