"""Grade exact membership only after freezing the question-independent field supports."""

import hashlib
import sys

import numpy as np

from src.caraway import normalized
from src.caraway_stats import group_ids
from src.chervil import stream
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.mulberry import Page
from src.mulberry_grade import describe, exact, group
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .mulberry_count import receipts, stamp


def build(part, old):
    from .ginkgo_caps import restore
    from .ginkgo_ledger import read

    d = read(part)
    x = restore(part)
    labels = []
    units = []
    multi = []
    m = hashlib.sha256()
    for i, (p, (s, u, title, seen, t)) in enumerate(zip(stream(part), tags(part), strict=True)):
        check((p.shard, p.j, normalized(p.s["title"])) == (s, u, title))
        check(
            seen == x["flags"][i]
            and np.array_equal(x["head"][i], [1, bool(t.long), bool(t.short), bool(t.text)])
        )
        labels.append(title)
        a = Page.from_reader(p)
        stamp(m, p, a)
        multi.append(bool(t.text) and all(len(key) > 1 for key in t.text))
        units.append(exact(a, p.bits, t.text))
        if (i + 1) % 1000 == 0:
            print("priced", part, i + 1, flush=True)
    check(np.array_equal(group_ids(labels), d["groups"]))
    check(all(r["sources"] == m.hexdigest() for r in table("mulberry_" + part + "_counts")))
    return group(part, d, x, np.asarray(multi, bool), np.stack(units), old)


def run(part, action):
    check(part in ("val", "eval") and action in ("export", "verify", "replay"))
    receipts(part)
    q = part.upper()
    check_seals(
        "MULBERRY-GRADE",
        "MULBERRY-GRADE-CODE",
        "MULBERRY-" + q + "-COUNTS",
        "GINKGO-PLAN",
        "GINKGO-STATS",
        "GINKGO-BOUNDS",
        "GINKGO-LEDGER-CODE",
        "GINKGO-CAPS-CODE",
        "GINKGO-" + q + "-GRADED",
    )
    if action != "export":
        check_seals("MULBERRY-" + q + "-GRADED")
    label = "mulberry_" + part + "_"
    path = RESULTS / (label + "titles.npz")
    check(path.exists() or action == "export")
    tables = {t: [] for t in ("summary", "crossings", "paired")}
    with np.load(RESULTS / f"ginkgo_{part}_titles.npz") as old:
        if action != "replay":
            data = build(part, old)
            print("frozen", part, save(path, data), flush=True)
        with np.load(path) as f:
            meta = {t: old[t] for t in ("names", "direct", "matched")}
            for k in PANELS[part]:
                result = describe(k, {**meta, k: old[k]}, f)
                for key, rows in zip(tables, result, strict=True):
                    tables[key].extend(rows)
                print("paired", part, k, len(tables["paired"]), flush=True)
    for name, rows in tables.items():
        key = label + name
        if action == "export":
            write(key, rows)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", action, part, key, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
