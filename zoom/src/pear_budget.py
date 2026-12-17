"""Choose on one queue and certify costs of all fixed mixtures on another."""

from dataclasses import dataclass

import numpy as np

from .pear import FAMILIES, grid
from .rowan import check

SCORES = ("f1", "source", "late", "hard")
TOLERANCE = 0.01
EPS = 2.0e-8


def assess(scores, reference):
    y = np.asarray(scores, float)
    anchor = np.asarray(reference, float)
    check(
        y.ndim == 2
        and y.shape[1] == 4
        and anchor.shape == (4,)
        and np.isfinite(y).all()
        and np.isfinite(anchor).all()
    )
    check(
        (y >= 0).all()
        and (y <= 1 + 1e-12).all()
        and (anchor >= 0).all()
        and (anchor <= 1 + 1e-12).all()
    )
    return np.maximum(0, (anchor - TOLERANCE - y).max(1))


def rank(shortfall, work, f1, seq):
    check(
        np.isfinite([shortfall, work, f1, seq]).all()
        and 0 <= shortfall <= 1
        and work > 0
        and 0 <= f1 <= 1 + 1e-12
    )
    return (0.0 if shortfall <= 1e-12 else shortfall, work, -f1, seq)


def choose(rows):
    rules = grid()
    check(len(rows) == len(rules))
    seen = {}
    for i, (r, p) in enumerate(zip(rows, rules, strict=True)):
        check(
            r["stage"] == "tune"
            and int(r["index"]) == i
            and r["policy"] == p.tag
            and int(r["n"]) == 2048
        )
        if p.kind not in FAMILIES:
            continue
        key = rank(float(r["shortfall"]), int(r["token_layers"]), float(r["f1"]), i)
        if p.kind not in seen or key < seen[p.kind][0]:
            seen[p.kind] = (key, i)
    return tuple(seen[k][1] for k in FAMILIES)


@dataclass(frozen=True)
class Certificate:
    feasible: bool
    lower: float
    upper: float
    weight: np.ndarray
    multiplier: np.ndarray
    mean: np.ndarray

    def audit(self, quality, work, floors):
        y, c, t = inputs(quality, work, floors)
        w, dual = self.weight, self.multiplier
        check(
            w.shape == c.shape
            and dual.shape == t.shape
            and (w >= 0).all()
            and (dual >= 0).all()
            and np.isfinite(w).all()
            and np.isfinite(dual).all()
            and abs(w.sum() - 1) < 1e-11
        )
        v = w @ y
        check(np.max(np.abs(v - self.mean)) < 1e-11)
        if self.feasible:
            check((v >= t - 1e-9).all())
            upper = float(w @ c)
            lower = float((c - y @ dual).min() + dual @ t)
        else:
            check(abs(dual.sum() - 1) < 1e-11)
            upper = float((t - v).max())
            lower = float(dual @ t - (y @ dual).max())
            check(lower > 0)
        check(
            np.isfinite([lower, upper]).all()
            and abs(lower - self.lower) < 1e-11
            and abs(upper - self.upper) < 1e-11
            and abs(upper - lower) <= EPS
        )
        return self


def inputs(quality, work, floors):
    y, c, t = map(lambda x: np.asarray(x, float), (quality, work, floors))
    check(
        y.ndim == 2 and min(y.shape) > 0 and y.shape == (c.size, t.size) and c.ndim == t.ndim == 1
    )
    check(np.isfinite(y).all() and np.isfinite(c).all() and np.isfinite(t).all() and (c > 0).all())
    return y, c, t


def mixture(quality, work, floors):
    """The cost scale is one full queue. Optimize a common shortfall if infeasible."""
    from scipy.optimize import linprog

    y, c, t = inputs(quality, work, floors)
    args = dict(
        method="highs",
        b_ub=-t,
        b_eq=[1.0],
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    one = np.ones(len(c))
    out = linprog(c, A_ub=-y.T, A_eq=[one], **args)
    if out.success:
        w = np.maximum(out.x, 0)
        w /= w.sum()
        v = w @ y
        dual = np.maximum(-out.ineqlin.marginals, 0)
        lo = float(dual @ t + np.min(c - y @ dual))
        hi = float(w @ c)
        result = Certificate(True, lo, hi, w, dual, v)
    else:
        check(out.status == 2)
        out = linprog(
            np.r_[one * 0, 1.0],
            A_ub=-np.column_stack((y.T, np.ones(len(t)))),
            A_eq=[np.r_[one, 0.0]],
            **args,
        )
        check(out.success)
        w = np.maximum(out.x[:-1], 0)
        w /= w.sum()
        v = w @ y
        dual = np.maximum(-out.ineqlin.marginals, 0)
        check(dual.sum() > 0)
        dual /= dual.sum()
        lo = float(dual @ t - np.max(y @ dual))
        hi = float(np.max(t - v))
        result = Certificate(False, lo, hi, w, dual, v)
    return result.audit(y, c, t)
