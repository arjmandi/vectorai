"""Recheck joint bounds under a fixed forward table cap. No human marks are read."""

import csv
import math
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np

from src.clause_data import RESULTS
from src.native import extension
from src.nest_check import verify
from src.nest_mixed import Mixed
from src.nest_price import Priced
from src.nest_reduce import Reduced

from .common import write
from .nest_benchmark import obtain
from .nest_solve import CAPS, READERS, output

RUNS = {
    "original": (Mixed, 1200000),
    "room": (Mixed, 36000000),
    "priced": (Priced, 1200000),
    "small": (Priced, 300000),
}


class Monitor:
    """Count the double slots of the two C++ tables including the initial row."""

    def __init__(self):
        self.backend = extension("nest_cost").run
        self.work = self.table = self.aux = self.together = self.calls = 0

    def __call__(self, value, fee, allowed, b):
        size = math.prod(int(k) + 1 for k in b)
        count = size * (value.shape[1] + 1)
        self.calls += 1
        self.work += count
        self.table = max(self.table, count)
        self.aux = max(self.aux, size * 2)
        self.together = max(self.together, count + size * 2)
        return self.backend(value, fee, allowed, b)


def measure(item, name, setup):
    i, p, q, c, w, plans, upper, paid = item
    solver, cells = RUNS[name]
    watch = Monitor()
    with patch.object(extension("nest_cost"), "run", watch):
        t = clock()
        s = Reduced(p, q, c)
        j = solver(s, w, CAPS, reserve=513, inner=513, passes=2, cells=cells)
        j.resume(plans[0], upper, *plans[1:])
        z = j.advance(2047)
        bill = clock() - t
    drift = verify(p, q, w, c, z, CAPS)
    calls = getattr(j, "paid_probes", 0)
    if watch.calls != j.lattice + calls or watch.table > cells:
        raise ArithmeticError("Lost a table")
    return dict(
        doc=i,
        method=name,
        n=len(c),
        cells=cells,
        time=bill,
        earlier=paid + setup,
        sum=bill + paid + setup,
        split=z.split,
        open=z.remaining,
        revisits=j.visits,
        price=calls,
        cuts=getattr(j, "tighter", 0),
        calls=watch.calls,
        work=watch.work,
        peak=watch.table,
        reverse=watch.aux,
        together=watch.together,
        price_peak=getattr(j, "buffer", 0),
        price_work=getattr(j, "pass_rows", 0),
        score=z.value,
        upper=z.upper,
        gap=z.gap,
        done=int(z.gap <= 3e-6 + 1e-11),
        drift=drift,
        improvement=z.value - float(s.value(plans[1], w).sum()),
    ), z.views.copy()


def run():
    for k in ("claim_sheet", "claim_restrict", "claim_mixture", "nest_cost"):
        extension(k)
    records = []
    masks = {}
    rng = np.random.default_rng(433)
    for model in READERS:
        with open(RESULTS / f"sheet_cost_{model}_test.csv") as f:
            start = {int(r["doc"]): float(r["built"]) for r in csv.DictReader(f)}
        with np.load(output(model, "test")) as f:
            original = f["views"][-1]
        with open(RESULTS / f"nest_{model}_test.csv") as f:
            old = {int(r["doc"]): r for r in csv.DictReader(f) if r["method"] == "coupled"}
        choices = []
        for item in obtain(model, "test"):
            i = item[0]
            current = {}
            for name in rng.permutation(list(RUNS)).tolist():
                record, view = measure(item, name, start[i])
                current[name] = record, view
            base, b = current["original"]
            if (
                abs(base["score"] - float(old[i]["low"])) > 1e-9
                or abs(base["upper"] - float(old[i]["high"])) > 1e-8
            ):
                raise ArithmeticError("Unable to recover earlier interval")
            if (
                max(r["score"] for r, _ in current.values())
                > min(r["upper"] for r, _ in current.values()) + 1e-8
            ):
                raise ArithmeticError("Disjoint intervals")
            for rank, (r, x) in enumerate(current.values()):
                records.append(
                    dict(
                        model=model,
                        order=rank,
                        changed=int((b != x).any()),
                        flips=int((b != x).sum()),
                        difference=r["score"] - base["score"],
                        **r,
                    )
                )
            choices.append(np.stack([current[k][1] for k in RUNS]))
            if i % 10 == 0 or i == 82 or max(v[0]["time"] for v in current.values()) > 0.5:
                print(
                    model,
                    i,
                    {
                        k: (round(v[0]["time"], 4), v[0]["split"], round(v[0]["gap"], 9))
                        for k, v in current.items()
                    },
                    flush=True,
                )
                write("nest_price", records)
        masks[model] = np.concatenate(choices, axis=2)
        if not np.array_equal(masks[model][0], original):
            raise ArithmeticError("Unable to recover original schedule")
    write("nest_price", records)
    np.savez_compressed(RESULTS / "nest_price.npz", methods=list(RUNS), **masks)


if __name__ == "__main__":
    run()
