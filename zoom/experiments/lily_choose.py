"""Commit every selected reply before accessing any new selected grade."""

from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.lily_choose import METHODS, scores, select, verify
from src.lily_model import check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .damage_inputs import records
from .jury_choose import sequence
from .lily_fit import restore
from .lily_prepare import HOME, read

VISIBLE = ("membership", "mask", "question", "n", "prefix", "ids", "lengths")


def decisions(family):
    return HOME / (family + "-choice.npz")


def confirm(family, d, table):
    check_seals("LILY-OBSERVED", "LILY-CHOOSE-CODE")
    log = {r["method"]: r for r in records("lily_choices") if r["family"] == family}
    check(tuple(log) == METHODS)
    seq = sequence(family)
    got = select(d, seq, table)
    verify(d, seq, table, got)
    with np.load(decisions(family)) as z:
        check(set(z) == set(got))
        for k, v in got.items():
            check(np.array_equal(z[k], v))
            check(sha256(v.tobytes()).hexdigest() == log[k]["digest"])
    return got


def main():
    check_seals("LILY-CHOOSE-CODE", "LILY-FIT-CODE", "LILY-FIT", "JURY-CHOOSE-CODE")
    rows = []
    timed = []
    for panel in ("found", "given"):
        d = read(panel, VISIBLE)
        forecasts = restore(panel, d)
        start = clock()
        points = scores(d, forecasts)
        elapsed = clock() - start
        for family in (panel, "book") if panel == "given" else (panel,):
            order = sequence(family)
            begin = clock()
            chosen = select(d, order, points)
            selection = clock() - begin
            t = clock()
            verify(d, order, points, chosen)
            audit = clock() - t
            np.savez(decisions(family), **chosen)
            with np.load(decisions(family)) as f:
                check(tuple(f) == METHODS)
                for k, v in chosen.items():
                    check(np.array_equal(v, f[k]))
                    rows.append(
                        dict(
                            family=family,
                            method=k,
                            requests=len(v),
                            paths=v.shape[1],
                            steps=v.shape[2],
                            digest=sha256(v.tobytes()).hexdigest(),
                        )
                    )
            timed.append(
                dict(
                    family=family,
                    panel=panel,
                    requests=len(d["ids"]),
                    paths=len(order),
                    steps=order.shape[1],
                    score=elapsed,
                    select=selection,
                    audit=audit,
                    sha=digest(decisions(family)),
                )
            )
            print("verified", family, len(rows), round(audit, 3), flush=True)
    write("lily_choices", rows)
    write("lily_timings", timed)


if __name__ == "__main__":
    main()
