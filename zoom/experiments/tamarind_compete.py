"""Fit and independently refit the twelve competitive retrieval heads."""

import sys
from time import perf_counter as clock

from src.guten import check
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tamarind_compete import path, prepare, reopen
from src.tamarind_residual import CONFIGS, EPOCHS, GROUPS, NAMES, fit_loop
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def seal():
    check_seals(
        "TAMARIND-RECORD",
        "TAMARIND-FIT",
        "TAMARIND-RESIDUAL-PLAN",
        "TAMARIND-RESIDUAL-CORE",
        "TAMARIND-RESIDUAL-CODE",
    )


def file(name, data, act):
    f = path(name)
    check(f.exists() == (act == "verify"))
    row = dict(
        name=name,
        sha=save(f, data),
        bytes=f.stat().st_size,
        values=fingerprint(*(data[k] for k in sorted(data))),
    )
    reopen(row)
    return row


def run(act):
    check(act in ("export", "verify"))
    seal()
    if act == "verify":
        check_seals("TAMARIND-COMPETE")
    check(len(set(NAMES)) == len(NAMES) == 228)
    stamps = []
    logs = []
    start = clock()
    for group in GROUPS:
        params, sources = prepare(group)
        stamps.append(file(group, params, act))
        print(act, group, "training inputs", round(clock() - start, 2))
        for plan in CONFIGS:
            if plan.group != group:
                continue
            states = {}
            for epoch, w, stats in fit_loop(plan, sources):
                if epoch in EPOCHS:
                    states["epoch" + str(epoch)] = w
                logs.append(dict(name=plan.name, epoch=epoch, stored=int(epoch in EPOCHS), **stats))
                print(act, plan.name, epoch, round(stats["loss"], 6), round(clock() - start, 2))
            stamps.append(file(plan.name, states, act))
        del sources
    check(len(stamps) == 14 and len(logs) == 96)
    for k, rows in (("models", stamps), ("loss", logs)):
        name = "tamarind_residual_" + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    run(*sys.argv[1:])
