"""Compare owner assignments with the previous bit-preserving reference on fitting prompts."""

from dataclasses import replace

import mlx.core as mx
import numpy as np

from src.petal import check
from src.petal_compare import deviations
from src.petal_device import prepare
from src.petal_gather import measure as full
from src.petal_layout import groups
from src.petal_owner import Owner
from src.petal_owner_device import execute, measure
from src.tulip import LABELS, digest, path, source
from src.velocity_store import check_seals

from .tulip_pilot import device, read, write


def isolation(net, rows, labels):
    out = []
    for j, d in groups(rows, 768, 4096):
        if len(d.leaves) < 2:
            continue
        for last in (False, True):
            x = Owner.make(d, last).verify(d)
            y = execute(net, d, labels, x)
            mx.eval(y)
            for u in sorted({0, len(d.leaves) // 2, len(d.leaves) - 1}):
                ids = d.ids.copy()
                foreign = ~d.mask[d.leaves[u]]
                ids[foreign] = (ids[foreign] + 35771) % 151643
                z = execute(net, replace(d, ids=ids), labels, x)
                mx.eval(z)
                e = np.abs(np.asarray(z) - np.asarray(y))
                out.append(
                    dict(
                        start=j,
                        last=int(last),
                        leaf=u,
                        block=len(d.ids),
                        masked=int(foreign.sum()),
                        protected=float(e[u].max()),
                        moved=float(e.max()),
                        different=int((e[u] != 0).sum()),
                    )
                )
        if len(out) >= 12:
            break
    check(out and all(row["different"] == 0 for row in out))
    return out


def main():
    check_seals(
        "PETAL-CORE",
        "PETAL-CHECKS",
        "PETAL-LAYOUT-CODE",
        "PETAL-OWNER-CODE",
        "PETAL-OWNER-PLAN",
        "TULIP-RESOLUTION",
        "TULIP-OWNER-CODE",
        "TULIP-INPUTS-TRAIN",
        "TULIP-INPUT-CODE",
        "TULIP-PILOT-CODE",
    )
    r = read("inputs_train")[0]
    _, v = source(r["book"], r["sha"])
    rows = v[:258]
    (ref,) = [p for p in read("agreement") if p["name"] == "step8"]
    f = path(r["book"], "pilot-step8")
    check(digest(f) == ref["sha"])
    with np.load(f) as z:
        target = z["values"]
    net, log = device()
    print(log, flush=True)
    table = prepare(net, LABELS)
    measure(net, rows[:3], table, 768, 2048, verify=True)
    out = []
    for expanded, reverse in ((3072, False), (4096, False), (4096, True)):
        for mode in ("full", "first", "last"):
            mx.reset_peak_memory()
            asks = rows[::-1] if reverse else rows
            if mode == "full":
                scores, meta = full(net, asks, table, 768, expanded)
                meta["queries"] = meta["attention"]
            else:
                scores, meta = measure(net, asks, table, 768, expanded, mode == "last")
            err = deviations(target, scores[::-1] if reverse else scores)
            row = dict(
                mode=mode,
                expanded=expanded,
                reverse=int(reverse),
                **meta,
                maximum=mx.get_peak_memory(),
                **err,
            )
            print(
                expanded,
                mode,
                reverse,
                meta["physical"],
                meta["attention"],
                meta["queries"],
                round(meta["elapsed"], 2),
                row["maximum"],
                err["max_all"],
                err["changed"],
                flush=True,
            )
            out.append(row)
    checks = isolation(net, rows, table)
    write("owner", out)
    write("foreign", checks)
    print("verified", len(out), len(checks), flush=True)


if __name__ == "__main__":
    main()
