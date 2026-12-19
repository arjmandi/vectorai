"""Numerics, a directional witness and the exact binary ambiguity of a given prefix."""

import json
from itertools import combinations
from time import perf_counter as clock

import numpy as np
from pool_field import Field, identify, observed
from pool_trial import TEMP, TREATMENTS, VERSIONS
from pool_wire import read
from qa_rate import combine
from surface_fit import ROOT
from surface_regions import load

from common import save_json, verify


def derivatives(f):
    link = f.pairs
    x = f.initial

    def fd(v, h):
        return (f.drift(x + h * v) - f.drift(x - h * v)) / (2 * h)

    # Choose the largest forward effect at a directed pair with no reverse incidence.
    val = -1.0
    for j in np.argsort(-f.prior, kind="stable")[:24]:
        v = np.zeros_like(x)
        v[0, j] = 1.0
        q = abs(fd(v, 1.0e-4))
        q[:, link[0] == link[0, j]] = 0.0
        b, i = np.unravel_index(q.argmax(), q.shape)
        if q[b, i] > val:
            val = q[b, i]
            witness = (int(j), int(b), int(i))
    j, b, i = witness
    assert b != 0 and j != i and link[b, j] == link[b, i] and link[0, i] != link[0, j]
    v = np.zeros_like(x)
    w = v.copy()
    v[0, j] = w[b, i] = 1.0
    out = []
    for h in (1.0e-3, 1.0e-4, 1.0e-5):
        out.append(
            dict(h=h, forward=float((fd(v, h) * w).sum()), reverse=float((fd(w, h) * v).sum()))
        )
    return dict(column=[0, j], row=[b, i], estimates=out)


def enumerate_small(f, limit=4):
    # This is a radius-limited diagnostic, not information available at deployment.
    link = f.pairs
    y = f.observation
    universe, must, ok = identify(link, y)
    assert ok
    candidates = np.flatnonzero(universe)
    counts = []
    best = None
    first = None
    second = None
    for radius in range(limit + 1):
        count = 0
        if radius >= int(must.sum()):
            for option in combinations(np.flatnonzero(universe & ~must), radius - int(must.sum())):
                sel = must.copy()
                sel[list(option)] = True
                if np.array_equal(observed(link, sel, len(y)) > 0, y):
                    mask = np.flatnonzero(sel).tolist()
                    count += 1
                    if first is None:
                        first = mask
                    elif second is None:
                        second = mask
                    value = float(f.prior[sel].sum())
                    if best is None or value > best["score"]:
                        best = dict(score=value, mask=mask)
        counts.append(count)
    return dict(
        eligible=len(candidates),
        mandatory=int(must.sum()),
        through=limit,
        counts=counts,
        first=first,
        second=second,
        best_prior=best,
    )


def audit(packet):
    f = Field(packet)
    t = clock()
    ref = f.belief(f.integrate(128))
    elapsed = clock() - t
    checks = []
    for steps in (4, 8, 16, 32, 64):
        t = clock()
        z = f.belief(f.integrate(steps))
        checks.append(
            dict(
                steps=steps,
                elapsed_s=clock() - t,
                largest=float(abs(z - ref).max()),
                relative=float(np.linalg.norm(z - ref) / np.linalg.norm(ref)),
                minimum_margin=float(np.min(abs(ref))),
                disagreements=int(((z > 0) != (ref > 0)).sum()),
            )
        )
    return dict(
        derivative=derivatives(f),
        ref_s=elapsed,
        checks=checks,
        sparse=enumerate_small(f) if len(f.observation) == 32 else None,
    )


def main():
    p = combine(load())
    summary = json.loads((TEMP / "manifest.json").read_text())
    out = {}
    for v in VERSIONS:
        tab = out[v] = {}
        for b in TREATMENTS:
            r = summary[v]["rates"][str(b)]["field"]
            path = verify(TEMP / f"{v}-{b}-field", r["sha256"])
            z = tab[str(b)] = audit(read(path.read_bytes(), p))
            print(v, b, z["derivative"]["estimates"][1], z["checks"][2], z["sparse"], flush=True)
    save_json(ROOT / "pool-audit.json", out)


if __name__ == "__main__":
    main()
