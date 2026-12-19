"""Verify old and new screens on the same questions, retaining only anonymous grouped results."""

import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src.caraway_stats import group_ids
from src.chervil import stream
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.kapok_bank import stream as banks
from src.kapok_decisions import stream as decisions
from src.kapok_inputs import stamp
from src.lupine_grade import header
from src.moringa_grade import MEASURES, TRANSITIONS, position, trace
from src.moringa_layout import NAMES
from src.moringa_panel import answers, changes, pack, paired, solver, summary
from src.oregano_display import NAMES as OLD
from src.oregano_zoom import COSTS
from src.oregano_zoom import position as inspect
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def capture(part, earlier):
    from .ginkgo_ledger import read
    from .kapok_select import chosen
    from .moringa_views import reopen
    from .oregano_decide import restore
    from .oregano_grade import thresholds
    from .oregano_views import reopen as older

    for side in ("VAL", "EVAL"):
        check_seals("MORINGA-" + side + "-VIEWS")
    base = read(part)
    old = restore(part)
    old_cut = thresholds()
    best, cut = chosen()
    n = SIZES[part][0]

    def allocate(q):
        return (np.empty((n, len(MEASURES), q, 3), bool), np.empty((n, q, 3, len(COSTS)), "u1"))

    left, prior = allocate(len(OLD))
    keep, expenses = allocate(len(NAMES))
    multi = np.empty(n, bool)
    transitions = np.empty((n, len(TRANSITIONS), 3), bool)
    titles = []
    fingerprint = hashlib.sha256()
    t = clock()
    history = []
    source = zip(
        stream(part),
        banks(part),
        decisions(part),
        reopen(part),
        older(part),
        tags(part),
        strict=True,
    )
    for i, (p, b, r, d, screen, item) in enumerate(source):
        stamp(fingerprint, p)
        shard, j, title, flag, truth = item
        check((p.shard, p.j, base["flags"][i]) == (shard, j, flag))
        titles.append(title)
        check(np.array_equal(header(truth)[:4], base["head"][i]))
        outcome, fee = inspect(p, truth, screen, old, old_cut, i)
        check((fee >= 0).all() and (fee <= 224).all())
        left[i], prior[i] = outcome, fee
        result, cost, required, shift = position(p, b, r, d, truth, best, cut)
        check((cost >= 0).all() and (cost <= 224).all())
        keep[i], expenses[i], multi[i], transitions[i] = result, cost, required, shift
        history.append({k: d[k].copy() for k in ("locked", "value", "stats", "history")})
        if (i + 1) % 500 == 0:
            print("audit", part, i + 1, round(clock() - t, 2), flush=True)
    check(
        fingerprint.hexdigest()
        == str(old["records"])
        == table(f"moringa_{part}_views")[-1]["inputs"]
    )
    check(len(titles) == n and np.array_equal(group_ids(titles), base["groups"]))
    totals = trace({k: np.stack([v[k] for v in history]) for k in history[0]})
    del history
    return pack(part, base, earlier, left, prior, keep, expenses, multi, transitions, totals)


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    pre = f"MORINGA-{part.upper()}"
    check_seals(
        "MORINGA-ZOOM-PLAN",
        "MORINGA-ZOOM-CORE",
        "MORINGA-ZOOM-CODE",
        pre + "-VIEWS",
        "OREGANO-ZOOM-CORE",
        "OREGANO-ZOOM-CODE",
        "OREGANO-STATISTICS",
        "OREGANO-STATS",
        "OREGANO-" + part.upper() + "-ZOOM",
        "KAPOK-SELECTED",
        "KAPOK-" + part.upper() + "-PANEL",
    )
    if act != "export":
        check_seals(pre + "-ZOOM")
    root = f"moringa_{part}_zoom"
    path = RESULTS / (root + ".npz")
    with np.load(RESULTS / f"oregano_{part}_zoom.npz") as a:
        earlier = dict(a)
    if act != "replay":
        data = capture(part, earlier)
        check(path.exists() or act == "export")
        print("hash", part, save(path, data), flush=True)
        del data
    with np.load(path) as a:
        d = dict(a)
    for k, f in (
        ("summary", summary),
        ("changes", changes),
        ("solver", solver),
        ("paired", paired),
        ("answers", answers),
    ):
        rows = []
        for key in PANELS[part]:
            rows += f(d, earlier, key)
            print(part, act, k, key, len(rows), flush=True)
        name = root + "_" + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in rows])


if __name__ == "__main__":
    run(*sys.argv[1:])
