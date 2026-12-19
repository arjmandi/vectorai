"""Reproduce the original independent reader and retain only valid continuation traces."""

import json
import sys

import numpy as np

from src import mango, quince, rescue_policy
from src.data import CACHE, OUT
from src.guten import check
from src.mango_replay import paid
from src.papaya import ARMS, HOME, canonical, complete, model, path
from src.squadshifts_rules import NO_PROPOSAL
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .ash_read import open_collection
from .common import write


def control(stage, reader, rule, raw):
    ans = canonical(reader, rule, raw)
    f = CACHE / "pear" / (stage + ".npz")
    check(digest(f) == table("pear_" + stage + "_reads")[0]["sha256"])
    with np.load(f) as z:
        j = z["indices"].tolist().index(3)
        check(
            np.array_equal(z["trace"][j], ans.act.trace)
            and np.array_equal(z["mask"][j], ans.act.mask)
        )
        check(np.array_equal(z["code"][j], ans.code))
    return ans


def system(stage, q):
    from .overtake_select import law

    state, _ = open_collection(stage)
    reader = model(state, q["source"], law())
    locked = json.loads((OUT / "rescue-settings.json").read_bytes())
    rule, count = rescue_policy.plan(locked)[NO_PROPOSAL]
    check(
        count is None
        and (rule.before, rule.after_time, rule.vote, rule.u, rule.v, rule.tilt)
        == (0.75, 1, 0, 2, 8, 4)
    )
    return reader, rule


def run(stage, action):
    check(stage in mango.SPLITS and action in ("export", "verify"))
    check_seals(
        "PAPAYA-PLAN",
        "PAPAYA-CORE",
        "PAPAYA-PATH-CODE",
        "PEAR-READ-CODE",
        "RESCUE-SELECT",
        "RESCUE-FIT",
        "RESCUE-SELECT-CODE",
        "OVERTAKE-SELECT-CODE",
        "QUINCE-CORE",
        "MANGO-GRADE-CODE",
        "YEW-" + stage.upper(),
    )
    if action == "verify":
        check_seals("PAPAYA-" + stage.upper() + "-PATHS")
    HOME.mkdir(exist_ok=True, parents=True)
    q = quince.reopen(stage)
    reader, rule = system(stage, q)
    d = mango.reopen(stage)
    raw, cost = paid(stage, d)
    old = control(stage, reader, rule, raw[0])
    x = complete(reader, rule, raw, cost)
    a = old.act.mask != 0
    check(np.array_equal(old.act.trace[a], x["trace"][0, a]))
    check(np.array_equal(old.code[a], 2 * x["win"][0, a, -1] + 1))
    f = path(stage)
    check(f.exists() or action == "export")
    h = save(f, x)
    rows = []
    for j, (r, u, v, b) in enumerate(ARMS):
        t = x["depth"][j]
        rows.append(
            dict(
                stage=stage,
                index=j,
                reader=r,
                u=u,
                v=v,
                tilt=b,
                n=len(t),
                old_opens=a.sum(),
                visits=t.sum(),
                more=(t > 1).sum(),
                full=(t == 8).sum(),
                layers=x["bill"][j, :, -1, 0].sum(),
                pairs=x["bill"][j, :, -1, 1].sum(),
                bytes=f.stat().st_size,
                sha=h,
            )
        )
    label = "papaya_" + stage + "_paths"
    if action == "export":
        write(label, rows)
    check(table(label) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", stage, action, len(rows), rows[0]["visits"], h, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
