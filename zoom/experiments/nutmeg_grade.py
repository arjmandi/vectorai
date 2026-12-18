"""Link all unmarked legal cuts to the frozen upper-bound inventories."""

import sys
import time

import numpy as np

from src.caraway import normalized
from src.caraway_stats import group_ids
from src.chervil import stream
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.kapok_bank import stream as banks
from src.lupine_grade import header
from src.nutmeg_grade import analyze, bounds, options, pack, verify
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .ginkgo_caps import restore
from .nutmeg_blocks import Inventory


def gather(part):
    archive = restore(part)
    inv = Inventory()
    outcomes = []
    titles = []
    start = time.perf_counter()
    for i, (p, b, item) in enumerate(zip(stream(part), banks(part), tags(part), strict=True)):
        s, j, title, earlier, t = item
        check(
            (s, j, title, earlier) == (p.shard, p.j, normalized(p.s["title"]), archive["flags"][i])
        )
        check(np.array_equal(archive["head"][i], header(t)[:4]))
        titles.append(title)
        g = inv.add(p)
        y = bounds(g.guards, options(p, b, t))
        verify(y, archive["costs"][i])
        outcomes.append(y)
        if (i + 1) % 500 == 0:
            print(part, i + 1, round(time.perf_counter() - start, 2), flush=True)
    inv.verify(part)
    check(np.array_equal(group_ids(titles), archive["groups"]))
    return pack(part, archive, np.stack(outcomes))


def reconcile(part, rows):
    old = table(f"kapok_{part}_ceilings")
    for row in rows:
        if row["guard"] == "wide":
            for k in ("union", "supported"):
                (ref,) = [
                    t
                    for t in old
                    if t["part"] == row["part"] and t["rule"] == k and t["subset"] == "all"
                ]
                check(row[k] == int(ref["screen" + str(row["width"])]))


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    pre = "NUTMEG-" + part.upper()
    check_seals(
        "NUTMEG-PLAN",
        "NUTMEG-CORE",
        "NUTMEG-BLOCKS-CODE",
        "NUTMEG-GRADE",
        "NUTMEG-GRADE-CODE",
        "NUTMEG-VAL-BLOCKS",
        "NUTMEG-EVAL-BLOCKS",
        "KAPOK-" + part.upper() + "-GRADED",
        "GINKGO-" + part.upper() + "-CAPS",
    )
    if act != "export":
        check_seals(pre + "-GRADED")
    name = f"nutmeg_{part}"
    path = RESULTS / (name + "_titles.npz")
    if act != "replay":
        data = gather(part)
        check(path.exists() or act == "export")
        print("hash", part, save(path, data), flush=True)
    with np.load(path) as a:
        d = dict(a)
    out = [[], []]
    for k in PANELS[part]:
        for v, w in zip(out, analyze(d, k), strict=True):
            v.extend(w)
    reconcile(part, out[0])
    for key, rows in zip(("caps", "paired"), out, strict=True):
        t = name + "_" + key
        if act == "export":
            write(t, rows)
        check(table(t) == [{k: str(v) for k, v in x.items()} for x in rows])
        print("checked", t, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
