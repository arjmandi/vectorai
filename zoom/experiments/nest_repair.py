"""Revisit only reader-document pairs without a closed numerical bound. No marked evidence."""

import csv
import time

import numpy as np

from experiments.common import write
from experiments.nest_benchmark import obtain
from experiments.sheet_menu import CAPS, READERS
from src.clause_data import RESULTS
from src.native import extension
from src.nest_mixed import Mixed
from src.nest_reduce import Reduced


def verify(p, q, w, c, z):
    if (z.views[:-1] & ~z.views[1:]).any() or np.any(z.views @ c > CAPS):
        raise ArithmeticError("Infeasible")
    # Independent state pass on the original chain in unscaled probability units.
    # States for zero with no prior requirement, zero after a requirement, and one.
    a, b = p.astype(np.longdouble), q.astype(np.longdouble)
    rows = []
    for keep in z.views:
        empty = np.ones(len(w), dtype=np.longdouble)
        zero = np.zeros_like(empty)
        one = np.zeros_like(empty)
        for u, v, ok in zip(a, b, keep, strict=True):
            empty, zero, one = (
                empty * (1 - u),
                zero * (1 - u) + one * (1 - v),
                ((empty + zero) * u + one * v) * ok,
            )
        support = (one + zero) / np.where(empty < 1, 1 - empty, 1)
        rows.append(support @ w)
    drift = abs(float(sum(rows)) - z.value)
    if drift > 1e-8:
        raise ArithmeticError("Primal value discrepancy")
    return drift


def trial(data, method, cells, stops):
    i, p, q, c, w, plans, upper, paid = data
    t = time.perf_counter()
    s = Reduced(p, q, c)
    j = Mixed(s, w, CAPS, reserve=513, inner=513, passes=2, cells=cells, priority=method)
    j.resume(plans[0], upper, *plans[1:])
    for k in stops:
        z = j.advance(k)
        elapsed = time.perf_counter() - t
        drift = verify(p, q, w, c, z)
        done = z.gap <= 3e-6 + 1e-11
        yield (
            dict(
                doc=i,
                method=method,
                cells=cells,
                cap=k,
                splits=z.split,
                open=z.remaining,
                score=z.value,
                upper=z.upper,
                gap=z.gap,
                done=int(done),
                error=drift,
                seconds=elapsed,
                table=j.lattice,
                skipped=j.unbuilt,
                largest=j.states,
                work=j.visited,
                **{f"words_{n}": v for n, v in zip(CAPS, z.views @ c, strict=True)},
            ),
            z.views.copy(),
        )
        if done:
            break


def run():
    for k in ("claim_sheet", "claim_restrict", "claim_mixture", "nest_cost"):
        extension(k)
    output = []
    solutions = {}
    for model in READERS:
        with open(RESULTS / f"nest_{model}_test.csv") as f:
            failures = {
                int(r["doc"]): r
                for r in csv.DictReader(f)
                if r["method"] == "coupled" and int(r["reached"]) == 0
            }
        if not failures:
            continue
        for data in obtain(model, "test"):
            if data[0] not in failures:
                continue
            base = failures[data[0]]
            for mode, cells in (("clash", 1200000), ("weight", 1200000), ("clash", 12000000)):
                for row, views in trial(data, mode, cells, [0, 15, 255, 2047, 8191, 32767]):
                    if (
                        row["upper"] < float(base["low"]) - 1e-8
                        or row["score"] > float(base["high"]) + 1e-8
                    ):
                        raise ArithmeticError("Contradictory interval")
                    output.append(
                        dict(model=model, prior_bound=base["high"], prior_score=base["low"], **row)
                    )
                    write("nest_repair", output)
                    print(
                        model,
                        data[0],
                        mode,
                        cells,
                        row["splits"],
                        row["score"],
                        row["gap"],
                        row["seconds"],
                        flush=True,
                    )
                    solutions[f"{model}_{data[0]}_{mode}_{cells}"] = views
                # Always include the matched-size original. Only escalate if necessary.
                if mode == "weight" and any(
                    v["done"] for v in output if v["model"] == model and v["doc"] == data[0]
                ):
                    break
    if output:
        np.savez_compressed(RESULTS / "nest_repair.npz", **solutions)


if __name__ == "__main__":
    run()
