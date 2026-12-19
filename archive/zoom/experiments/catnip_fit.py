"""Fit and independently repeat the complete path catalog."""

import sys
from time import perf_counter as clock

import numpy as np

from src.catnip_features import DIMS, HOME, checksum
from src.catnip_fit import SCHEDULE, Panel, key
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .catnip_features import reload
from .common import write


def read():
    check_seals("CATNIP-FITTED")
    results = table("catnip_fit")
    with np.load(HOME / "weights.npz") as f:
        b = np.array(f["beta"])
    check(b.shape == (len(results), DIMS))
    for row, coef, config in zip(results, b, SCHEDULE, strict=True):
        check(row["tag"] == key(*config) and row["beta"] == checksum(coef))
    return b


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "CATNIP-PLAN",
        "CATNIP-FIT-PLAN",
        "CATNIP-CORE",
        "CATNIP-MODEL",
        "CATNIP-FIRST-CODE",
        "CATNIP-FEATURES",
        "CATNIP-SOLVE",
        "CATNIP-SOLVE-CODE",
        "THISTLE-CORE",
        "LILAC-INPUTS",
    )
    if action == "verify":
        check_seals("CATNIP-FITTED")
    from .lilac_inputs import dataset

    start = clock()
    panel = Panel.load(*reload("train"), dataset("train"))
    print("assembled", panel.data.shape, panel.signature, round(clock() - start, 2), flush=True)
    records = []
    coeff = []
    for config in SCHEDULE:
        t = clock()
        row, beta = panel.fit(*config)
        records.append(row)
        coeff.append(beta)
        print(
            row["tag"],
            row["reward"],
            row["iterations"],
            row["grad"],
            row["direction"],
            round(clock() - t, 2),
            flush=True,
        )
    if action == "export":
        save(HOME / "weights.npz", dict(beta=np.stack(coeff)))
        write("catnip_fit", records)
    check(table("catnip_fit") == [{k: str(v) for k, v in r.items()} for r in records])
    if action == "verify":
        check(np.array_equal(np.stack(coeff), read()))
    print("verified", action, len(coeff), round(clock() - start, 2), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
