"""Compute the coupled alternatives using only the forecast, words and earlier plans."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.clause_data import RESULTS
from src.native import extension
from src.nest_mixed import Mixed
from src.nest_reduce import Reduced

from .common import write
from .nest_benchmark import obtain
from .sheet_menu import CAPS, READERS, ROOT

STOPS = (0, 3, 15, 63, 255, 2047)
NAMES = ["coupled_" + str(k) if k != STOPS[-1] else "coupled" for k in STOPS]


def output(model, phase):
    return ROOT / f"coupled-{model}-{phase}.npz"


def run(model, phase):
    if model not in READERS or phase not in ("dev", "test"):
        raise ValueError("Check evaluation inputs")
    with open(RESULTS / f"sheet_cost_{model}_{phase}.csv") as f:
        setup = {int(v["doc"]): float(v["built"]) for v in csv.DictReader(f)}
    with open(RESULTS / f"sheet_search_{model}_{phase}.csv") as f:
        duplicate = {
            int(v["doc"]): float(v["seconds"])
            for v in csv.DictReader(f)
            if v["method"] == "joint" and int(v["cap"]) == max(CAPS)
        }
    extension("claim_sheet")
    extension("claim_restrict")
    extension("claim_mixture")
    extension("nest_cost")
    data = []
    rows = []
    for i, p, q, c, w, plans, upper, paid in obtain(model, phase):
        t = clock()
        s = Reduced(p, q, c)
        j = Mixed(s, w, CAPS, reserve=513, inner=513, passes=2)
        direct = float(s.value(plans[1], w).sum())
        front = float(s.value(plans[2], w).sum())
        start = j.resume(plans[0], upper, *plans[1:])
        masks = []
        old = start
        for stop, name in zip(STOPS, NAMES, strict=True):
            z = j.advance(stop)
            if (z.views[:-1] & ~z.views[1:]).any() or np.any(z.views @ c > CAPS):
                raise ArithmeticError("Lost a mandatory quotation")
            if (
                z.upper > old.upper + 1.0e-8
                or z.value < old.value - 1.0e-9
                or z.value > j.top + 1.0e-8
            ):
                raise ArithmeticError("Inconsistent bounds")
            if abs(s.value(z.views, w).sum() - z.value) > 1.0e-9:
                raise ArithmeticError("Score mismatch")
            old = z
            masks.append(z.views)
            bill = clock() - t
            rows.append(
                dict(
                    doc=i,
                    n=len(c),
                    method=name,
                    cap=stop,
                    split=z.split,
                    open=z.remaining,
                    bound=j.top,
                    independent=j.uncoupled,
                    broad=direct,
                    short=front,
                    low=z.value,
                    high=z.upper,
                    gap=z.gap,
                    reached=int(z.gap <= 3.0e-6 + 1.0e-11),
                    profit=z.value - direct,
                    profit_high=z.upper - direct,
                    nesting_low=max(0.0, j.uncoupled - z.upper),
                    nesting_high=max(0.0, j.top - z.value),
                    paid=paid,
                    original=setup[i] + paid + duplicate[i],
                    seconds=bill,
                    total=setup[i] + paid + bill,
                    paths=z.paths,
                    layers=z.layers,
                    nodes=z.nodes,
                    skipped=z.reuse,
                    dates=z.screened,
                    sweeps=z.checks,
                    top_offers=j.visits,
                    clipped=j.truncated,
                    removed=j.pruned,
                    contracted=j.projected,
                    credit=j.saved,
                    dp=j.lattice,
                    skips=j.unbuilt,
                    states=j.visited,
                    largest=j.states,
                    final=j.final,
                    pivots=j.pivots,
                )
            )
        data.append(np.stack(masks))
        print(
            model,
            phase,
            i,
            round(bill, 4),
            z.split,
            round(z.gap, 10),
            round(z.value - direct, 8),
            flush=True,
        )
        write(f"nest_{model}_{phase}", rows)
    file = output(model, phase)
    partial = file.with_suffix(".writing.npz")
    np.savez_compressed(partial, names=NAMES, views=np.concatenate(data, axis=2))
    partial.replace(file)


if __name__ == "__main__":
    for key in sys.argv[2:] or READERS:
        run(key, sys.argv[1])
