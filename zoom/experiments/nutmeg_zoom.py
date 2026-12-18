"""Verify every structural change against the historical evidence, then compute paired effects."""

import sys
import time

import numpy as np

from src.caraway import normalized
from src.caraway_stats import group_ids
from src.chervil import stream
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.lupine_grade import header
from src.moringa_grade import MEASURES
from src.nutmeg_panel import pack, paired, summary
from src.nutmeg_place import NAMES
from src.nutmeg_zoom import ADDED, SHIFT, STATS, position
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def capture(part, earlier, recent):
    from .nutmeg_blocks import Inventory
    from .nutmeg_reference import read
    from .nutmeg_views import reopen
    from .oregano_decide import restore
    from .oregano_grade import thresholds

    check_seals("NUTMEG-VAL-VIEWS", "NUTMEG-EVAL-VIEWS")
    ref = read(part)
    old = restore(part)
    cut = thresholds()
    n = SIZES[part][0]
    extra = np.empty((n, len(MEASURES), len(ADDED), 3), bool)
    fees = {k: np.zeros((len(NAMES), 3, len(STATS)), "i8") for k in PANELS[part]}
    shifts = {k: np.zeros((len(NAMES), 3, len(SHIFT)), "i8") for k in PANELS[part]}
    inventory = Inventory()
    start = time.perf_counter()
    titles = []
    for i, (p, d, item) in enumerate(zip(stream(part), reopen(part), tags(part), strict=True)):
        s, j, title, flag, t = item
        check((s, j, title, flag) == (p.shard, p.j, normalized(p.s["title"]), ref["flags"][i]))
        check(np.array_equal(header(t)[:4], ref["head"][i]))
        titles.append(title)
        g = inventory.add(p)
        outcome, costs, v = position(p, d, g, old, cut, i, t, ref["left"][i])
        extra[i] = outcome
        for k, include in zip(PANELS[part], (True, flag, not flag), strict=False):
            if include:
                fees[k] += costs
                shifts[k] += v
        if (i + 1) % 500 == 0:
            print("audit", part, i + 1, round(time.perf_counter() - start, 2), flush=True)
    check(len(titles) == n and np.array_equal(group_ids(titles), ref["groups"]))
    inventory.verify(part)
    return pack(part, ref, earlier, recent, extra, fees, shifts)


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    pre = f"NUTMEG-{part.upper()}"
    check_seals(
        "NUTMEG-PLAN",
        "NUTMEG-CORE",
        "NUTMEG-PLACE-PLAN",
        "NUTMEG-PLACE",
        "NUTMEG-REFERENCE-PLAN",
        "NUTMEG-REFERENCE",
        "NUTMEG-ZOOM-CORE",
        "NUTMEG-ZOOM-CODE",
        pre + "-VIEWS",
        pre + "-REFERENCE",
        "OREGANO-" + part.upper() + "-ZOOM",
        "MORINGA-" + part.upper() + "-ZOOM",
    )
    if act != "export":
        check_seals(pre + "-ZOOM")
    root = f"nutmeg_{part}_zoom"
    path = RESULTS / (root + ".npz")
    with np.load(RESULTS / f"oregano_{part}_zoom.npz") as a:
        earlier = dict(a)
    with np.load(RESULTS / f"moringa_{part}_zoom.npz") as a:
        recent = dict(a)
    if act != "replay":
        data = capture(part, earlier, recent)
        check(path.exists() or act == "export")
        print("hash", part, save(path, data), flush=True)
        del data
    with np.load(path) as a:
        d = dict(a)
    for k, f in (("summary", summary), ("paired", paired)):
        rows = []
        for key in PANELS[part]:
            rows += f(d, earlier, recent, key)
            print(part, act, k, key, len(rows), flush=True)
        name = root + "_" + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in rows])


if __name__ == "__main__":
    run(*sys.argv[1:])
