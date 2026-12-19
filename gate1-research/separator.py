"""Find a convex-hull intersection in a selected offset or its larger factor dictionary."""

import json

import numpy as np
from factor_lab import ROOT, fc, heads
from held import DEST, RECORDS
from panel import TMP
from scipy.optimize import linprog

from common import save_json, verify
from machine import attributes


def test(basis, target):
    # Relax all integer coefficients and allow a free intercept, which helps the direct model.
    signs = np.where(target, 1.0, -1.0)
    a = np.column_stack([np.ones(len(basis)), basis]) * signs[:, None]
    matrix = np.vstack([np.ones(len(a)), a.T])
    b = np.r_[1.0, np.zeros(a.shape[1])]
    r = linprog(np.zeros(len(a)), A_eq=matrix, b_eq=b, bounds=(0, None), method="highs")
    if not r.success:
        assert r.status == 2
        feasible = linprog(
            np.zeros(a.shape[1]), A_ub=-a, b_ub=-np.ones(len(a)), bounds=(None, None)
        )
        assert feasible.success and (a @ feasible.x).min() > 0.99999
        return dict(separable=True)
    mask = np.flatnonzero(r.x > 1e-10)
    residual = np.linalg.norm(matrix[:, mask] @ r.x[mask] - b, np.inf)
    return dict(
        separable=False, indices=mask.tolist(), weights=r.x[mask].tolist(), residual=float(residual)
    )


def audit():
    head, _ = heads()
    entries = {}
    for title in ("40-mixed-420", "41-edit42-420"):
        records = json.loads((DEST / f"{title}.json").read_text())
        y = np.load(TMP / f"{title}.npy")
        labels = attributes.infer(y, head)[0].reshape(-1, 9, 5)
        for m in ("factor_ode", "factor_linear", "factor_direct"):
            wire = verify(RECORDS / title / m, records[m]["sha256"]).read_bytes()
            g, ids, _, _ = fc.read(wire)
            for j in range(9):
                t = labels[:, j, 0]
                if not (t == 1).any():
                    continue
                assert set(t) == {0, 1}
                cols = ids[ids % 9 == j] // 9
                selected = test(g.matrix[:, cols], t == 1)
                full = test(g.matrix, t == 1)
                row = dict(
                    offset=j,
                    columns=cols.tolist(),
                    rank=g.matrix.shape[1],
                    selected=selected,
                    full=full,
                    alphabet=(g.labels.max(0) + 1).tolist(),
                    count=int(t.sum()),
                )
                if not selected["separable"]:
                    ind = selected["indices"]
                    row["classes"] = g.labels[ind].tolist()
                    row["signs"] = t[ind].tolist()
                key = f"{title}-{m}-{j}"
                entries[key] = row
                print(
                    key,
                    len(cols),
                    selected["separable"],
                    full["separable"],
                    len(selected.get("indices", [])),
                    selected.get("residual", 0),
                )
    save_json(ROOT / "separator.json", entries)


if __name__ == "__main__":
    audit()
