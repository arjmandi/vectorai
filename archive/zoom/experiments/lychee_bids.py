"""Compute only bids, before access to human answers or correct source locations."""

import sys

import numpy as np

from src import mango, papaya_order, quince
from src.guten import check
from src.lychee import ARMS, HOME, OPEN, later, openings, path
from src.mango_replay import paid
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .papaya_path import system


def run(stage, action):
    check(stage in mango.SPLITS and action in ("export", "verify"))
    check_seals(
        "LYCHEE-PLAN",
        "LYCHEE-CORE",
        "LYCHEE-BIDS-CODE",
        "PAPAYA-CORE",
        "PAPAYA-ORDER-CODE",
        "PAPAYA-PATH-CODE",
        "PAPAYA-" + stage.upper() + "-ORDERS",
        "MANGO-GRADE-CODE",
        "QUINCE-CORE",
        "RESCUE-SELECT",
        "RESCUE-FIT",
        "OVERTAKE-SELECT-CODE",
    )
    if action == "verify":
        check_seals("LYCHEE-" + stage.upper() + "-BIDS")
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    old = papaya_order.reopen(stage)
    out = openings(d, q, old)
    reader, _ = system(stage, q)
    raw, _ = paid(stage, d)
    out.update(later(reader, raw, old))
    HOME.mkdir(exist_ok=True, parents=True)
    loc = path(stage)
    check(loc.exists() or action == "export")
    sha = save(loc, out)
    summary = []
    for h, (r, u, v, b) in enumerate(ARMS):
        y = out["later"][h]
        summary.append(
            dict(
                stage=stage,
                arm=h,
                reader=r,
                u=u,
                v=v,
                bonus=b / 2,
                n=len(y),
                openings=len(OPEN),
                continuations=y.size,
                positive=int((y > 0).sum()),
                second=int((y[:, 0] > 0).sum()),
                prefixes=8 * len(y),
                different=0,
                max_abs_error=out["errors"][h],
                sha=sha,
            )
        )
    stem = "lychee_" + stage + "_bids"
    if action == "export":
        write(stem, summary)
    check(table(stem) == [{k: str(v) for k, v in row.items()} for row in summary])
    print(
        stage, action, sha, out["errors"].max(), len(summary) * 8 * len(y), np.sum(out["later"] > 0)
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
