"""Verify every prefix offer with corrupted, unopened signals and future ranks."""

import sys

import numpy as np

from src import mint, mint_rules, papaya_order, quince
from src.apricot import HOME, NAMESP, Inputs, path
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(stage, action):
    check(stage in ("pilot", "tune", "check") and action in ("export", "verify"))
    check_seals(
        "APRICOT-PLAN",
        "APRICOT-RULES-PLAN",
        "APRICOT-CORE",
        "APRICOT-BID-CODE",
        "MINT-CORE",
        "MINT-RULES-CORE",
        "MINT-TUNE-GRADED",
        "MINT-CHECK-GRADED",
    )
    if action == "verify":
        check_seals("APRICOT-" + stage.upper() + "-OFFERS")
    raw = mint.reopen(stage)
    q = quince.reopen(stage)
    paths = papaya_order.reopen(stage)
    d = mint_rules.reopen(stage)
    arrays = []
    details = []
    for a, name in enumerate(NAMESP):
        item = Inputs.load(a, raw, q, paths, d)
        x = item.evaluate()
        other = item.evaluate(alter=True)
        check(np.array_equal(x, other))
        y = x[:, :, :, 1] - x[:, :, :, 0]
        details.append(
            dict(
                stage=stage,
                route=name,
                n=len(item.prior),
                values=x.size,
                changed=int((x != other).sum()),
                larger=int((y > 1e-12).sum()),
                more=float(y.mean()),
                max_offer=float(x.max()),
            )
        )
        arrays.append(x)
    HOME.mkdir(exist_ok=True, parents=True)
    file = path(stage)
    check(action == "export" or file.exists())
    sha = save(file, dict(offers=np.stack(arrays)))
    rows = [dict(v, sha=sha) for v in details]
    key = "apricot_" + stage + "_offers"
    if action == "export":
        write(key, rows)
    check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print(
        "verified",
        stage,
        action,
        sha,
        file.stat().st_size,
        sum(v["values"] for v in rows),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
