"""Price optimal queries, including planning, against two fixed reflected summations."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
from math import isqrt
from time import perf_counter as clock

import numpy as np

from src.native import extension
from src.strand import conductance, power, reflected, root
from src.strata import ensure, plan, read_window
from src.strata_block import read_blocked, table

from .common import write
from .reader_replay import records
from .stride_full import EPS, NAMES, digest, probes
from .stride_local import E, N
from .stride_optimal import down, up


def blocked(mode, ix, tol):
    t = clock()
    weights = table(mode)[0]
    prepare = clock() - t
    p = clock()
    plans = [plan(N, mode, j, tol) for j in ix]
    planning = clock() - p
    start = clock()
    rows = []
    for proposal in plans:
        lo, hi, count, folded = read_blocked(proposal)
        mid = (lo + hi) / 2
        value = F(float(mid))
        err = max(value - lo, hi - value)
        rows.append((lo, hi, count, folded, (hi - lo) / 2, err))
    reading = clock() - start
    return (
        plans,
        rows,
        dict(
            setup=prepare,
            table=weights.nbytes,
            planning=planning,
            reading=reading,
            visits=np.mean([v[2] for v in rows]),
            distinct=np.mean([v[2] for v in rows]),
            folded=int(sum(int(v[3]) for v in rows)),
            success=sum(int(v[-1] <= F(tol)) for v in rows),
            maximum=max(up(v[-1]) for v in rows),
            digest=sha256(str(rows).encode()).hexdigest(),
        ),
    )


def check_windows(mode, ix, old):
    for eps in EPS:
        plans, rows, times = blocked(mode, ix, eps)
        maximum = F(0)
        for i, (p, (lo, hi, count, *_rest)) in enumerate(zip(plans, rows, strict=True)):
            first, last = read_window(p)
            maximum = max(maximum, abs(lo - first), abs(hi - last))
            prior = old[(NAMES[mode], i, eps)]
            ensure(sha256(str((p, first, last)).encode()).hexdigest() == prior["sha"])
            ensure(count == int(prior["count"]) and lo <= last and hi >= first)
        print(NAMES[mode], eps, times["success"], round(times["reading"], 3), flush=True)
        yield dict(
            path=NAMES[mode],
            tol=eps,
            requests=len(ix),
            **times,
            rational=sum(int(v[-2] <= F(eps)) for v in rows),
            minimum_slack=down(F(eps) - max(v[-1] for v in rows)),
            difference=up(maximum),
        )


def fixed(mode, ix, tol, mult):
    start = clock()
    r = int(mult) * isqrt(conductance(mode))
    a, work, raw = reflected(N, mode, ix, r)
    reading = clock() - start
    return dict(
        setup=0.0,
        table=0,
        planning=0.0,
        reading=reading,
        visits=2 * r + 1,
        distinct=work.mean(),
        folded=0,
        success=int((a[:, 3] <= tol).sum()),
        maximum=a[:, 3].max(),
        digest=digest(raw, a),
    )


def benchmark(ix):
    current = {}
    times = []
    for cycle, order in enumerate(permutations(("blocks", "28", "32"))):
        for slot, name in enumerate(order):
            power.cache_clear()
            root.cache_clear()
            table.cache_clear()
            common = (3, ix, EPS[-1])
            data = blocked(*common)[2] if name == "blocks" else fixed(*common, name)
            cost = data["reading"] + data["planning"]
            ensure(current.setdefault(name, data["digest"]) == data["digest"])
            print(cycle, slot, name, data["success"], round(cost, 3), flush=True)
            times.append(
                dict(
                    cycle=cycle,
                    slot=slot,
                    method=name,
                    requests=len(ix),
                    **data,
                    total=cost,
                    cold=cost + data["setup"],
                )
            )
    return times


def main():
    ix = probes(E, 64)
    extension("strata_block")
    extension("strand")
    old = {(r["path"], int(r["index"]), float(r["tol"])): r for r in records("stride_windows")}
    ensure(len(old) == 512)
    checks = [row for mode in (2, 3) for row in check_windows(mode, ix, old)]
    times = benchmark(ix)
    write("stride_blocks", checks)
    write("stride_clock", times)


if __name__ == "__main__":
    main()
