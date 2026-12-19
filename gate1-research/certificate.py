"""Find a strictly positive rational certificate for the serialized-basis linear decision."""

import json
from fractions import Fraction

import numpy as np
from factor_lab import ROOT, fc, heads
from held import DEST, RECORDS
from panel import TMP
from scipy.linalg import qr
from scipy.optimize import linprog

from common import digest, save_json, verify
from machine import attributes

EXAMPLE = "40-mixed-420"
METHOD = "factor_linear"


def matrix():
    name = EXAMPLE
    info = json.loads((DEST / f"{name}.json").read_text())[METHOD]
    inputs = json.loads((ROOT / "inputs.json").read_text())["sources"]
    y = np.load(verify(TMP / f"{name}.npy", inputs[name]["sha256"]))
    packet = verify(RECORDS / name / METHOD, info["sha256"])
    g, ids, _, _ = fc.read(packet.read_bytes())
    labels = attributes.infer(y, heads()[0])[0].reshape(-1, 9, 5)[:, 8, 0]
    assert set(labels) == {0, 1}
    cols = ids[ids % 9 == 8] // 9
    assert np.ptp(g.matrix[:, 0]) == 0 and 0 in cols
    z = np.column_stack([np.ones(len(labels)), g.matrix[:, cols[cols != 0]]])
    x = (2 * labels[:, None] - 1) * z
    return x, cols, digest(packet)


def solve(a, b):
    # Small dense exact Gaussian elimination.
    rows = [list(r) + [v] for r, v in zip(a, b, strict=True)]
    for j in range(len(rows)):
        i = next(i for i in range(j, len(rows)) if rows[i][j])
        rows[j], rows[i] = rows[i], rows[j]
        div = rows[j][j]
        rows[j] = [v / div for v in rows[j]]
        for k, r in enumerate(rows):
            if k != j and r[j]:
                rows[k] = [v - r[j] * u for v, u in zip(r, rows[j], strict=True)]
    return [r[-1] for r in rows]


def exact_check(x, w):
    assert all(v > 0 for v in w)
    for col in x.T:
        assert sum(Fraction(float(a)) * b for a, b in zip(col, w, strict=True)) == 0


def certify(x):
    trial = linprog(
        np.ones(len(x)), A_eq=x.T, b_eq=np.zeros(x.shape[1]), bounds=(1, None), method="highs"
    )
    assert trial.success, trial.message
    pivots = qr(x.T, mode="economic", pivoting=True)[2][: x.shape[1]]
    w = [Fraction(round(float(v) * 10**6), 10**6) for v in trial.x]
    for j in pivots:
        w[j] = Fraction(0)
    rhs = [-sum(Fraction(float(a)) * b for a, b in zip(col, w, strict=True)) for col in x.T]
    a = [[Fraction(float(t)) for t in col] for col in x[pivots].T]
    for ix, value in zip(pivots, solve(a, rhs), strict=True):
        w[ix] = value
    exact_check(x, w)
    return w


def main():
    x, cols, sha = matrix()
    w = certify(x)
    print("verified exact rational witness", len(w), x.shape[1], float(min(w)), float(max(w)))
    save_json(
        ROOT / "certificate.json",
        dict(
            source=EXAMPLE,
            method=METHOD,
            offset=8,
            columns=cols.tolist(),
            packet=sha,
            weights=[str(v) for v in w],
        ),
    )


if __name__ == "__main__":
    main()
