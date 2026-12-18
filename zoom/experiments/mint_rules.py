"""Lock every rule and depth before supplying the labels."""

import sys

import numpy as np

from src import mint, papaya_order, quince
from src.guten import check
from src.mint_rules import NAMESP, PATHS, N, Panel, file
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(stage, action):
    check(stage in ("pilot", "tune", "check") and action in ("export", "verify"))
    check_seals(
        "MINT-PLAN",
        "MINT-RULES-PLAN",
        "MINT-CORE",
        "MINT-INPUT-CODE",
        "MINT-RULES-CORE",
        "MINT-RULES-CODE",
        "LYCHEE-CORE",
        "LYCHEE-GRADE-CODE",
        "PAPAYA-ORDER-CODE",
        "QUINCE-CORE",
    )
    if action == "verify":
        check_seals("MINT-" + stage.upper() + "-RULES")
    q = quince.reopen(stage)
    paths = papaya_order.reopen(stage)
    inputs = mint.reopen(stage)
    n = len(inputs["leader"])
    out = np.empty((len(PATHS), 8, N, n), "u1")
    rows = []
    for a, name in enumerate(NAMESP):
        for level in range(1, 9):
            panel = Panel.load(a, level, q, paths, inputs)
            y = panel.decide()
            corrupted = panel.decide(True)
            check(np.array_equal(y, corrupted))
            out[a, level - 1] = y
            rows.append(
                dict(
                    stage=stage,
                    arm=name,
                    depth=level,
                    n=n,
                    rules=N,
                    unique=len({row.tobytes() for row in y}),
                    outputs=y.size,
                    edited_unchanged=int((y == corrupted).sum()),
                    fallback=int((y == 8).sum()),
                    changed=int((y != panel.incumbent).sum()),
                )
            )
        print(name, len(rows), flush=True)
    loc = file(stage)
    check(loc.exists() or action == "export")
    sha = save(loc, dict(choices=out))
    body = [dict(r, sha=sha) for r in rows]
    key = "mint_" + stage + "_rules"
    if action == "export":
        write(key, body)
    check(table(key) == [{k: str(v) for k, v in row.items()} for row in body])
    print(stage, action, sha, out.size, loc.stat().st_size, sum(v["unique"] for v in rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
