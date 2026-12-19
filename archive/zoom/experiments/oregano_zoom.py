"""Grade only after all choices and both sets of screens have been committed."""

import hashlib
import sys
from time import perf_counter as clock

import numpy as np

from src.caraway_stats import group_ids
from src.chervil import stream
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.lupine_grade import header
from src.oregano_display import NAMES
from src.oregano_panel import pack, paired, summary
from src.oregano_zoom import COSTS, MEASURES, position
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def capture(part):
    from .ginkgo_ledger import read
    from .lupine_read import stamp
    from .oregano_decide import restore
    from .oregano_grade import thresholds
    from .oregano_views import reopen

    for side in ("val", "eval"):
        check_seals("OREGANO-" + side.upper() + "-DISPLAYS")
    old = read(part)
    decisions = restore(part)
    cut = thresholds()
    n = SIZES[part][0]
    keep = np.zeros((n, len(MEASURES), len(NAMES), 3), bool)
    expenses = np.zeros((n, len(NAMES), 3, len(COSTS)), "u1")
    titles = []
    fingerprint = hashlib.sha256()
    tick = clock()
    for i, (p, screen, item) in enumerate(zip(stream(part), reopen(part), tags(part), strict=True)):
        stamp(fingerprint, p)
        shard, j, title, flag, truth = item
        check((p.shard, p.j, old["flags"][i]) == (shard, j, flag))
        titles.append(title)
        check(np.array_equal(header(truth)[:4], old["head"][i]))
        outcome, fees = position(p, truth, screen, decisions, cut, i)
        check((fees >= 0).all() and (fees <= 224).all())
        keep[i], expenses[i] = outcome, fees
        if not (i + 1) % 500:
            print("checked", part, i + 1, round(clock() - tick, 2), flush=True)
    check(fingerprint.hexdigest() == str(decisions["records"]))
    check(len(titles) == n and np.array_equal(group_ids(titles), old["groups"]))
    return pack(part, old, keep, expenses)


def execute(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    pre = "OREGANO-" + part.upper()
    check_seals(
        "OREGANO-ZOOM-PLAN",
        "OREGANO-ZOOM-CORE",
        "OREGANO-DISPLAY-CODE",
        "OREGANO-STATISTICS",
        "OREGANO-ZOOM-CODE",
        "OREGANO-STATS",
        "OREGANO-GRADE-CODE",
        "GINKGO-LEDGER-CODE",
        pre + "-GRADED",
        pre + "-DISPLAYS",
    )
    if act != "export":
        check_seals(pre + "-ZOOM")
    root = f"oregano_{part}_zoom"
    path = RESULTS / (root + ".npz")
    if act != "replay":
        data = capture(part)
        check(path.exists() or act == "export")
        print("hash", part, save(path, data), flush=True)
    with np.load(path) as a:
        d = dict(a)
    for k, f in (("summary", summary), ("paired", paired)):
        rows = []
        for key in PANELS[part]:
            rows += f(d, key)
            print(part, act, k, key, len(rows), flush=True)
        name = root + "_" + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in rows])


if __name__ == "__main__":
    execute(*sys.argv[1:])
