"""Count every proposed move and record time before any output or table formatting."""

from time import perf_counter as clock

import numpy as np

from src.hickory import Law
from src.juniper import demand
from src.redwood import RULES, sequence
from src.velocity_store import check_seals

from .common import write
from .hickory_design import support
from .juniper_run import SIZES


def compare(links, i, k, n=32):
    rows = []
    for mode in np.random.default_rng(662803 + i).permutation(RULES).tolist():
        begin = clock()
        law = Law.create(links)
        init = clock() - begin
        start = clock()
        cost = init
        valid = missed = 0
        best = np.inf
        for j, (desired, entry) in enumerate(sequence(law, mode, n)):
            cost += clock() - start
            move = entry.move
            info = move.info
            if j == 0:
                baseline = info.logdet
            valid += int(move.accepted)
            missed += int(move.invalid)
            if info.relative < best:
                best = info.relative
                index = j
            rows.append(
                dict(
                    index=i,
                    levels=len(links) + 1,
                    width=k,
                    method=mode,
                    iteration=j,
                    rank=info.rank,
                    accepted=valid,
                    rejections=j - valid,
                    invalid=missed,
                    desired=desired,
                    attempt=entry.attempted,
                    reason=entry.reason,
                    bad=int(move.invalid),
                    changed=int(move.accepted),
                    drift=entry.drift,
                    correction=entry.correction,
                    logdet=info.logdet,
                    gain=(info.logdet - baseline) / info.rank,
                    relative=info.relative,
                    best=best,
                    when=index,
                    required=move.quantity,
                    increase=move.gain,
                    discrepancy=move.discrepancy,
                    init=init,
                    wall=cost,
                )
            )
            start = clock()
    demand(len(rows) == (n + 1) * len(RULES))
    return rows


def run():
    check_seals(
        "REDWOOD-PLAN",
        "REDWOOD-CORE",
        "REDWOOD-SCALE-CODE",
        "REDWOOD-CHECK",
        "REDWOOD-REPLAY",
        "JUNIPER-CORE",
        "JUNIPER-RUN-CODE",
        "HICKORY-CORE",
        "HICKORY-CHECK-CODE",
    )
    rows = []
    for i, (n, k) in enumerate(SIZES):
        links = support(n, k, 20261217 + i)
        values = compare(links, i, k)
        rows.extend(values)
        print(
            n,
            k,
            [
                (v["method"], round(v["relative"], 6), v["accepted"], round(v["wall"], 3))
                for v in values
                if v["iteration"] == 16
            ],
            flush=True,
        )
    write("redwood_scale", rows)


if __name__ == "__main__":
    run()
