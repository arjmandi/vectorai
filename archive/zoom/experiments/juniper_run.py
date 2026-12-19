"""Price all attempted steps and record the final accepted design."""

import sys
from time import perf_counter as clock

import numpy as np

from src.hickory import Law
from src.juniper import CONTROLS, demand, trace
from src.velocity_store import check_seals

from .common import write
from .hickory_design import STEPS, support

SIZES = [(3, k) for k in (8, 32, 128, 256, 512)] + [
    (n, 32) for n in (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
]


def compare(links, part, key, seed):
    rows = []
    for mode in np.random.default_rng(20261221 + seed).permutation(CONTROLS).tolist():
        begin = clock()
        first = Law.create(links)
        init = clock() - begin
        start = clock()
        elapsed = worst = time = 0.0
        valid = missed = 0
        for j, move in enumerate(trace(first, mode, STEPS[-1])):
            elapsed += clock() - start
            if j == 0:
                baseline = move.info.logdet
                time = elapsed
            valid += int(move.accepted)
            missed += int(move.invalid)
            worst = max(worst, move.discrepancy)
            if j in STEPS:
                p = move.info
                rows.append(
                    dict(
                        part=part,
                        index=key,
                        method=mode,
                        levels=len(links) + 1,
                        vertices=sum(len(a) for a in first.marginal),
                        rank=p.rank,
                        iteration=j,
                        accepted=valid,
                        rejections=j - valid,
                        invalid=missed,
                        size=move.h,
                        logdet=p.logdet,
                        gain=(p.logdet - baseline) / p.rank,
                        relative=p.relative,
                        efficiency=1 / p.relative,
                        discrepancy=worst,
                        init=init,
                        measure=time,
                        elapsed=elapsed,
                        wall=init + elapsed,
                    )
                )
            start = clock()
    return rows


def synthetic():
    rows = []
    for i, (n, k) in enumerate(SIZES):
        links = support(n, k, 20261217 + i)
        values = compare(links, "synthetic", i, i)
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
    write("juniper_scale", rows)


def menus():
    from .edit_build import available
    from .edit_data import FIT
    from .ladder_data import VALID

    rows = []
    for key, parts, total in [("fit", FIT, 1263), ("valid", VALID, 384)]:
        n = 0
        for i, doc in enumerate(available(parts)):
            links = (doc.paths.left, doc.paths.right)
            group = compare(links, key, i, i + total)
            rows.extend(group)
            n += 1
            if i % 150 == 0:
                print(
                    key,
                    i,
                    *[
                        (a["method"], round(a["relative"], 6))
                        for a in group
                        if a["iteration"] == 16
                    ],
                    flush=True,
                )
        demand(n == total)
    write("juniper_menus", rows)


if __name__ == "__main__":
    check_seals(
        "JUNIPER-CORE",
        "JUNIPER-RUN-CODE",
        "JUNIPER-PLAN",
        "JUNIPER-CHECK",
        "HICKORY-CHECK-CODE",
        "HICKORY-CORE",
    )
    {"scale": synthetic, "menus": menus}[sys.argv[1]]()
