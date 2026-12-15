"""Arithmetic agreement of a progressive field. This study never needs answer labels."""

import sys
import time

import numpy as np
from scipy.special import rel_entr

from src.facet_bounds import approximate, preview
from src.facets import checked_partial, solve, threshold

from .facet_design import CACHE, load
from .hop_data import titles

T = 0.25
BITS = (4, 6, 8, 9, 10, 12, 14, 16, 20, 24, 32)
DEPTHS = (8, 16, 32, 64, 96, 128, 160, 176, 184, 190, 191, 192)
VIEWS = (1, 3, 5, 8, 32)
TARGETS = (0.0, 0.01, 0.025, 0.05)
CUSHION = 2e-10


def audit(p, kl, comparison, margin, views=VIEWS):
    order = np.argsort(-p, kind="stable")
    exact = np.argsort(-comparison, kind="stable")
    correct = np.array([set(order[:k]) == set(exact[:k]) for k in views])
    optimum = comparison[exact].cumsum()
    found = comparison[order].cumsum()
    regret = np.maximum(0, (optimum - found)[np.asarray(views) - 1])
    radius = threshold(p, views, margin)
    certified = radius > kl + CUSHION
    if np.any(certified & (~correct if margin == 0 else regret > margin + 2e-9)):
        raise ValueError(f"Certification mismatch, {margin} {kl} {radius} {regret}")
    return radius, regret, correct


def row(k, r):
    k = k.astype("d")
    w = np.ones(k.shape[1])
    start = time.perf_counter()
    sol = solve(k, r, w, temp=T, tol=1e-14)
    direct = time.perf_counter() - start
    assert sol.gap < 1e-12
    ref = sol.p
    outputs = {}
    for typ, ladder in (("bits", BITS), ("rows", DEPTHS)):
        values = []
        for level in ladder:
            if level == ladder[-1]:
                a, gap, elapsed = ref, 0, direct
            else:
                start = time.perf_counter()
                if typ == "bits":
                    lo, hi = preview(k, level)
                    a, gap = approximate(lo, hi, r, w, T, tol=1e-14)
                else:
                    active = np.zeros(len(r), bool)
                    active[np.argsort(-r, kind="stable")[:level]] = True
                    a, gap = checked_partial(
                        k[active], r, active, np.ones((len(k) - level, len(w))), w, T, tol=1e-14
                    )
                elapsed = time.perf_counter() - start
            kl = float(rel_entr(a, ref).sum())
            if kl > gap + 3e-8:
                raise ValueError(f"KL failure {gap} {kl}")
            radii = []
            for t in TARGETS:
                radius, regret, correct = audit(a, gap, ref, t)
                radii.append(radius)
            values.append(
                dict(radii=radii, loss=regret, exact=correct, kl=kl, bound=gap, evaluate=elapsed)
            )
        outputs.update({typ + "_" + key: np.array([v[key] for v in values]) for key in values[0]})
    outputs.update(direct=direct, residual=sol.gap)
    return outputs


def run(part):
    t0 = time.perf_counter()
    for j in titles(part):
        dst = CACHE / f"precision-{j}.npz"
        if dst.exists():
            continue
        x = load(j, ("kernel", "prior"))
        out = []
        for raw, prior in zip(x["kernel"], x["prior"], strict=True):
            out.append(row(raw, prior))
        tmp = dst.with_suffix(".temporary.npz")
        np.savez(tmp, **{key: np.array([v[key] for v in out]) for key in out[0]})
        tmp.replace(dst)
        print(j, len(out), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        run(job)
