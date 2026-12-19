"""Commit every schedule and prove agreement with the uncapped prefix path."""

import sys

import numpy as np

from src import mango, papaya, quince
from src.guten import check
from src.mango_replay import paid
from src.papaya_order import ORDER, extend, orders, path
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .papaya_path import system


def run(stage, action):
    check(stage in mango.SPLITS and action in ("export", "verify"))
    check_seals(
        "PAPAYA-PLAN",
        "PAPAYA-ORDER-PLAN",
        "PAPAYA-CORE",
        "PAPAYA-ORDER-CODE",
        "PAPAYA-PATH-CODE",
        "MANGO-WORK-CODE",
        "QUINCE-CORE",
    )
    if action == "verify":
        check_seals("PAPAYA-" + stage.upper() + "-ORDERS")
    q = quince.reopen(stage)
    reader, rule = system(stage, q)
    d = mango.reopen(stage)
    data = orders(d, q, reader.x.values["shortfall"])
    raw, cost = paid(stage, d)
    prev = papaya.reopen(stage)
    data.update(extend(reader, rule, raw, cost, prev))
    f = path(stage)
    check(action == "export" or f.exists())
    h = save(f, data)
    summary = [
        dict(
            stage=stage,
            n=len(d["ids"]),
            policies=len(ORDER),
            unique=len(np.unique(data["priority"], axis=0)),
            verified=int(prev["depth"].sum()),
            fixed=data["order"].shape[0] * 8,
            bytes=f.stat().st_size,
            sha=h,
        )
    ]
    label = "papaya_" + stage + "_orders"
    if action == "export":
        write(label, summary)
    check(table(label) == [{k: str(v) for k, v in row.items()} for row in summary])
    print("verified", action, summary[0], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
