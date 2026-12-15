"""Aggregate kernel comparisons by title. Times are not end-to-end inference."""

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write


def aggregate():
    table = pd.read_csv(RESULTS / "race_clock_shelf.csv")
    stress = pd.read_csv(RESULTS / "race_clock_stress.csv")
    assert not table[table.controlled == 1].failed.any()
    assert not stress[stress.controlled == 1].failed.any()
    rng = np.random.default_rng(411)
    take = rng.integers(16, size=(5000, 16))
    summary = []
    for tol, block in table.groupby("tol"):
        base = block[block.method == "shared"].sort_values("tag")
        assert list(base.tag) == list(range(16))
        den = base.seconds.values
        for name, rows in block.groupby("method"):
            part = rows.sort_values("tag")
            assert np.array_equal(part.requests, base.requests)
            t = part.seconds.values
            diff = t[take].sum(1) / den[take].sum(1)
            lo, hi = np.quantile(diff, [0.025, 0.975])

            def total(key, v=part):
                return np.nan if v[key].isna().any() else np.dot(v[key], v.requests)

            q = part.requests.sum()
            summary.append(
                dict(
                    tol=tol,
                    method=name,
                    guarantee=int(part.controlled.iloc[0]),
                    n=q,
                    books=len(part),
                    available=part.eligible.sum(),
                    failed=part.failed.sum(),
                    invalid=q - part.valid.sum(),
                    nodes=total("nodes") / q,
                    clear=total("clear"),
                    seconds=t.sum(),
                    ratio=t.sum() / den.sum(),
                    low=lo,
                    high=hi,
                    relative=part.relative.max(),
                    gradient=part.abs_grad.max(),
                )
            )
    write("race_clock_summary", summary)
    audit = []
    for suffix in ("_initial", ""):
        d = pd.read_csv(RESULTS / f"race_precision{suffix}.csv")
        for (case, tol, name), a in d.groupby(["case", "tol", "method"]):
            audit.append(
                dict(
                    run="before" if suffix else "corrected",
                    case=case,
                    tol=tol,
                    method=name,
                    n=len(a),
                    converged=int(a.converged.sum()),
                    passed=int(a.passed.sum()),
                    invalid=int(a.relative.isna().sum()),
                    relative=a.relative.max(),
                    gradient=a.gradient.max(),
                )
            )
    write("race_precision_summary", audit)


if __name__ == "__main__":
    aggregate()
