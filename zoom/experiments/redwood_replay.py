"""Localize every numerical rejection while reproducing the published small-step comparison."""

from collections import Counter

import numpy as np

from src.hickory import Law
from src.juniper import CONTROLS, demand
from src.redwood import sequence
from src.velocity_store import check_seals

from .common import write
from .hickory_design import STEPS, support
from .juniper_report import records
from .juniper_run import SIZES


def compare(rows, old):
    for row in rows:
        k = row["iteration"]
        if k not in STEPS:
            continue
        base = old[(row["index"], row["method"], k)]
        for field in ("rank", "levels", "accepted", "invalid", "rejections"):
            demand(int(base[field]) == row[field])
        for field in ("relative", "logdet", "size"):
            demand(np.isclose(float(base[field]), row[field], rtol=2e-10, atol=1e-11))


def run():
    check_seals(
        "REDWOOD-PLAN",
        "REDWOOD-CORE",
        "REDWOOD-REPLAY-CODE",
        "JUNIPER-CORE",
        "JUNIPER-RUN-CODE",
        "JUNIPER-SCALE",
        "JUNIPER-REPORT-CODE",
        "HICKORY-CORE",
        "HICKORY-CHECK-CODE",
    )
    old = {(int(r["index"]), r["method"], int(r["iteration"])): r for r in records("juniper_scale")}
    demand(len(old) == len(SIZES) * len(CONTROLS) * len(STEPS))
    rows = []
    for i, (n, k) in enumerate(SIZES):
        law = Law.create(support(n, k, 20261217 + i))
        for mode in CONTROLS:
            fragment = []
            valid = missed = 0
            for j, (desired, entry) in enumerate(sequence(law, mode, 16, True)):
                move = entry.move
                valid += move.accepted
                missed += move.invalid
                fragment.append(
                    dict(
                        index=i,
                        levels=n,
                        width=k,
                        method=mode,
                        iteration=j,
                        rank=move.info.rank,
                        relative=move.info.relative,
                        logdet=move.info.logdet,
                        accepted=valid,
                        rejections=j - valid,
                        invalid=missed,
                        desired=desired,
                        attempt=entry.attempted,
                        size=move.h,
                        drift=entry.drift,
                        reason=entry.reason,
                        bad=int(move.invalid),
                        changed=int(move.accepted),
                    )
                )
            compare(fragment, old)
            rows.extend(fragment)
            print(n, k, mode, dict(Counter(r["reason"] for r in fragment if r["bad"])), flush=True)
    write("redwood_replay", rows)
    print("matched", len(old), "checkpoints", len(rows), "observations")


if __name__ == "__main__":
    run()
