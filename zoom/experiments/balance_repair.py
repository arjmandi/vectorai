"""Same-run recovery and stronger fixed-depth controls using the same kernels."""

import numpy as np
import pandas as pd

from src.balance import integrate
from src.balance_repair import doubling, repair
from src.display_set import prefix, solve

from .balance_clock import TOL, summary, timed
from .balance_eval import Reader, distribution, predicted, rank
from .common import write
from .hop_data import titles


def rerun(j, reader):
    _, law, target, _ = distribution(reader, j)
    actions = {
        "accelerated": ("accelerated", 1024, TOL),
        "binary_history": ("binary_history", 1024, TOL),
        "fixed_35": ("accelerated", 35, 0.0),
        "fixed_22": ("accelerated", 22, 0.0),
        "binary_22": ("binary_history", 22, 0.0),
        "fixed_12": ("accelerated", 12, 0.0),
        "doubling": ("accelerated", 128, TOL),
        "quarter": ("quarter", 1024, TOL),
        "unit": ("unit", 1024, TOL),
    }
    ref = integrate(law, target, tol=1.0e-8)
    gold = ref.apply(law, target)
    choice, proof = solve(gold)
    order = rank(target.share)
    doubling(law, target, 1)
    rng = np.random.default_rng(998 + j)
    out = []
    for b in range(3):
        data = distribution(reader, j)[-1]
        for k in rng.permutation(list(actions)):
            if b and k in ("quarter", "unit"):
                continue
            rule, limit, tol = actions[k]
            if k == "doubling":
                a, time = timed(lambda: doubling(law, target))
            else:
                a, time = timed(lambda r=rule, m=limit, v=tol: integrate(law, target, r, m, v))
            initial_steps = a.report["steps"].copy()
            before = a.report["bound"].max()
            (p, miss), extra = timed(lambda a=a: repair(law, target, a, TOL))
            final, finish = timed(lambda p=p: p.apply(law, target))
            (pick, q), search = timed(lambda final=final: solve(final))
            score = predicted(gold, prefix(pick, order))["reward"]
            lost = proof["value"] - score
            upper = q["upper"] - q["value"] + p.report["bound"] + ref.report["bound"]
            if np.any(lost > upper + 1e-9):
                raise ArithmeticError("Incompatible decision guarantee")
            same = (np.sort(pick, axis=1) == np.sort(choice, axis=1)).all(1)
            out.append(
                dict(
                    book=j,
                    n=len(pick),
                    method=k,
                    repeat=b,
                    initial_steps=initial_steps.sum(),
                    initial_miss=miss,
                    initial_max=before,
                    initial=time,
                    extra=extra,
                    solve=time + extra,
                    field=time + extra + finish + search,
                    prescored=data["compute"] + time + extra + finish + search,
                    miss=int((p.report["bound"] > TOL).sum()),
                    calls=p.report["calls"].sum(),
                    steps=p.report["steps"].sum(),
                    max_steps=p.report["steps"].max(),
                    worst_bound=p.report["bound"].max(),
                    max_l1=p.report["l1"].max(),
                    max_peak=p.report["maximum"].max(),
                    worst_objective_increase=p.report["violation"].max(),
                    tight_miss=int((ref.report["bound"] > 1.0e-8).sum()),
                    no_search=int((q["upper"] > q["value"] + 1e-9).sum()),
                    rejected=p.report["rejected"].sum(),
                    change=int((~same).sum()),
                    loss=lost.mean(),
                    worst=lost.max(),
                )
            )
    return out


if __name__ == "__main__":
    reader = Reader("full_both")
    log = []
    for j in titles("test"):
        rows = rerun(j, reader)
        log.extend(rows)
        print(j, round(sum(v["solve"] for v in rows), 2), sum(v["miss"] for v in rows), flush=True)
        write("balance_repair_trials", log)
    table = pd.DataFrame(summary(log))
    a = pd.DataFrame(log)
    mid = a.groupby(["method", "book"], as_index=False).median(numeric_only=True)
    stats = mid.groupby("method", as_index=False)[["initial_miss", "initial", "extra"]].sum()
    merged = table.merge(stats, on="method")
    write("balance_repair", merged.to_dict("records"))
    print(
        merged[
            ["method", "initial_miss", "miss", "initial", "extra", "solve_ratio", "change"]
        ].to_string(index=False),
        flush=True,
    )
