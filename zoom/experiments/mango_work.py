"""Freeze zero-to-eight reader allocations before opening a single paid score."""

import argparse
from time import perf_counter as clock

from src.guten import check
from src.mango import SPLITS, reopen
from src.mango_work import body, file
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(stage, action):
    check_seals("MANGO-WORK-PLAN", "MANGO-WORK-CODE", "MANGO-CAPTURE-CODE", "MANGO-CORE")
    if action == "verify":
        check_seals("MANGO-" + stage.upper() + "-BUDGETS")
    d = reopen(stage)
    tick = clock()
    data = body(d)
    elapsed = clock() - tick
    check(action == "export" or file(stage).exists())
    h = save(file(stage), data)
    a = data["ledger"].reshape(-1, 4)
    name = "mango_" + stage + "_budget"
    row = dict(
        stage=stage,
        n=len(d["ids"]),
        policies=len(a),
        partial=int(a[:, 3].sum()),
        max_error=float(a[:, 2].max()),
        elapsed=elapsed,
        bytes=file(stage).stat().st_size,
        sha=h,
    )
    if action == "export":
        write(name, [row])
    (observed,) = table(name)
    check(all(str(v) == observed[k] for k, v in row.items() if k != "elapsed"))
    print("verified", action, stage, row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=SPLITS)
    p.add_argument("action", choices=("export", "verify"))
    args = p.parse_args()
    run(args.stage, args.action)
