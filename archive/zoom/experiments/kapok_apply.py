"""Replay all observations and export independent top choices before reference access."""

import sys
import time

from src.guten import check
from src.kapok_decide import METHODS, L, application, verify
from src.kapok_decisions import path, records
from src.kapok_inputs import measurements
from src.kapok_learn import models
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "reopen"))
    check_seals(
        "KAPOK-DECIDE-PLAN",
        "KAPOK-DECIDE",
        "KAPOK-APPLY-CODE",
        "KAPOK-MODELS",
        "KAPOK-LEARN-PLAN",
        "KAPOK-VAL-FEATURES",
    )
    name = f"kapok_{part}_decisions"
    if act != "export":
        check_seals("KAPOK-" + part.upper() + "-DECISIONS")
    if act == "reopen":
        print("reopened", part, sum(len(d["choice"]) for _, d in records(part)), flush=True)
        return
    prev = table(name) if act == "verify" else None
    start = time.perf_counter()
    tools = models()
    rows = []
    ready = time.perf_counter()
    opened = ready - start
    for j, (r, batch) in enumerate(measurements(part)):
        challenge = batch.digest()
        if part == "val":
            check(challenge == table("kapok_val_features")[j]["arrays"])
        f = path(part, j)
        check(not f.exists() if act == "export" else f.exists())
        a = time.perf_counter()
        values = application(batch, tools)
        b = time.perf_counter()
        verify(values)
        sha = save(f, values)
        end = time.perf_counter()
        row = {k: r[k] for k in ("part", "block", "offset", "pages", "distinct", "inputs")}
        row.update(
            learned=L, methods=len(METHODS), features=challenge, sha=sha, bytes=f.stat().st_size
        )
        if prev is None:
            row.update(
                setup=opened if j == 0 else 0.0, rebuild=a - ready, selection=b - a, storage=end - b
            )
        else:
            check(all(str(v) == prev[j][k] for k, v in row.items()))
        rows.append(row)
        ready = end
        print(
            part,
            act,
            j,
            row["distinct"],
            row["bytes"],
            round(b - a, 2),
            round(end - start, 2),
            flush=True,
        )
    if prev is None:
        write(name, rows)
    else:
        check(len(prev) == len(rows))
    print("verified", part, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
