"""Study computation left after all independent and two directional plans are known."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.clause_data import RESULTS, read
from src.nest_reduce import Reduced
from src.nest_reserve import ReservePlan
from src.sheet_controls import expected_sign

from .clause_calibrate import outfile
from .common import write
from .sheet_menu import CAPS, predictions


def obtain(model, fold):
    b = read(fold)
    with np.load(outfile(model, fold)) as f:
        x = dict(f)
    with np.load(predictions(model, fold)) as f:
        plans = dict(zip(f["methods"], f["displays"], strict=True))
    with open(RESULTS / f"sheet_search_{model}_{fold}.csv") as f:
        rows = {(int(v["doc"]), v["method"], int(v["cap"])): v for v in csv.DictReader(f)}
    for i, r in enumerate(b.rows):
        p, q, c = x["p"][r], x["q"][r], b.words[r]
        w = expected_sign(x["guess"][i], x["mentioned"][i], x["positive"][i])
        data = [plans[k][:, r] for k in ("joint_single", "joint", "joint_front")]
        upper = np.array([float(rows[i, "joint_single", cap]["upper"]) for cap in CAPS])
        first = sum(
            float(rows[i, k, cap]["seconds"])
            for k in ("joint_single", "joint", "joint_front")
            for cap in CAPS
            if k != "joint" or cap != CAPS[-1]
        )
        yield i, p, q, c, w, data, upper, first


def profile(model, bounds, **kwargs):
    rows = []
    for i, p, q, c, w, data, upper, paid in obtain(model, "dev"):
        t = clock()
        s = Reduced(p, q, c)
        j = ReservePlan(s, w, CAPS, **kwargs)
        zero = j.resume(data[0], upper, *data[1:])
        v0 = float(s.value(data[1], w).sum())
        earlier = float(s.value(data[2], w).sum())
        for stop in bounds:
            v = j.advance(stop)
            rows.append(
                dict(
                    doc=i,
                    n=len(c),
                    stop=stop,
                    work=v.split,
                    left=v.remaining,
                    top=j.top,
                    base=v0,
                    front=earlier,
                    independent=j.uncoupled,
                    zero=zero.value,
                    first=zero.gap,
                    value=v.value,
                    gap=v.gap,
                    bills=v.paths,
                    inner=v.nodes,
                    solves=v.layers,
                    closed=v.screened,
                    checks=v.checks,
                    passes=j.visits,
                    unresolved=j.truncated,
                    spent=j.saved,
                    short=s.builds,
                    seconds=clock() - t,
                    prior=paid,
                )
            )
        write(f"nest_probe_{model}", rows)
        print(
            i,
            round(clock() - t, 4),
            round(v0, 5),
            round(v.value, 5),
            round(v.gap, 8),
            v.split,
            j.visits,
            j.truncated,
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1:] != ["external"]:
        raise ValueError("This tuning run is limited to the public development reader")
    profile("external", (0, 3, 15, 63, 255), reserve=513, inner=513, passes=2)
