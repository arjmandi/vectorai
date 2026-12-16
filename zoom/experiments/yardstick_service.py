"""Freeze 1,800 fixed recipes on each panel before opening references for this comparison."""

import json
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.data import CACHE
from src.nearby import VIEWS
from src.nearby_model import Models
from src.overtake_trial import SAME, plan
from src.velocity_store import check_seals
from src.verdict_policy import PANELS
from src.yardstick import EXTRA, PROFILES, replay, validate

from .common import write
from .nearby_stream import questions, streams
from .overtake_select import PATH
from .overtake_service import restore
from .reader_replay import records
from .verdict_service import capture

HOME = CACHE / "yardstick"


def earlier(panel, y, ids):
    row = next(r for r in records("overtake_service") if r["panel"] == panel)
    out = restore(row, records("overtake_actions"), y, ids)
    return {k: x for k, x in out.items() if k.startswith("nearest_")}


def check_record(panel, y, raw, ids, stamp):
    file = HOME / (panel + ".npz")
    require(
        digest(file) == stamp["sha"]
        and stamp["panel"] == panel
        and int(stamp["requests"]) == len(raw) == PANELS[panel]
        and int(stamp["methods"]) == len(EXTRA)
        and all(ids[k] == stamp[k] for k in ids),
        "Wrong controls",
    )
    with np.load(file, allow_pickle=False) as t:
        require(set(t) == {"orders", "codes"}, "Changed record")
        orders, codes = t["orders"], t["codes"]
    old = earlier(panel, y, ids)
    anchor = plan(json.loads(PATH.read_text()))[SAME][0]
    checked = validate(y, raw, orders, codes, anchor, old)
    require(checked == int(stamp["verified"]) == 18, "Missing old control")
    return codes


def main():
    check_seals(
        "YARDSTICK-PLAN",
        "YARDSTICK-SERVICE-CODE",
        "OVERTAKE-SELECT",
        "OVERTAKE-SERVICE",
        "OVERTAKE-SERVICE-CODE",
        "NEARBY-FIT",
        "NEARBY-FIT-CODE",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    bank = questions()
    plans = []
    for panel, n in PANELS.items():
        t = perf_counter()
        y, raw, ids = capture(panel)
        words = streams(panel, y, bank)
        stats = []
        labels = []
        for view in VIEWS:
            source = Models(view, ("source",)).observe(y, words).values["source"]
            for v, u, q in PROFILES:
                if v == view:
                    stats.append(replay(y, source, u, q, raw))
                    labels.append((v, u, q))
        require(tuple(labels) == PROFILES, "Unexpected order")
        o, c = zip(*stats, strict=True)
        file = HOME / (panel + ".npz")
        np.savez_compressed(file, orders=np.stack(o), codes=np.stack(c))
        row = dict(
            panel=panel,
            requests=n,
            methods=len(EXTRA),
            orders=len(o),
            verified=18,
            **ids,
            sha=digest(file),
            bytes=file.stat().st_size,
        )
        check_record(panel, y, raw, ids, row)
        print(panel, n, len(EXTRA), round(perf_counter() - t, 3), flush=True)
        plans.append(row)
        del c, o, stats
    write("yardstick_service", plans)


if __name__ == "__main__":
    main()
