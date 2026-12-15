"""Transfer fixed review policies to arbitrary sentence sets or aligned word blocks."""

from dataclasses import dataclass

import numpy as np

from .elastic import priced, profile, reserve, trajectory, valid, weight
from .retain import Local, Policy

RULES = {
    "protected": Policy(100, 20, 1),
    "direct": Policy(50, 0, 1),
}
OTHER = ("fixed", "elastic", "half", "reserve", "log", "sum")
NAMES = (*OTHER, *RULES)


@dataclass
class Parts:
    # Rows may have different original positions in different questions.
    p: np.ndarray
    w: np.ndarray
    cost: np.ndarray
    where: np.ndarray | None = None

    def scatter(self, a, n):
        if self.where is None:
            return a
        if a[:, -1].any():
            raise ArithmeticError("Displayed cost-infeasible position")
        out = np.zeros((len(a), n, self.p.shape[1]), bool)
        out[:, self.where, np.arange(self.p.shape[1])] = a[:, :-1]
        return out


def shorten(p, c, maxwidth, width=8):
    """Prune equal-cost cells dominated at every cap. Keep the omitted log mass."""
    w = weight(p)
    c = np.asarray(c, "i")
    n, d = p.shape
    if len(c) != n or maxwidth < width or width < 1:
        raise ValueError("Check maximum width and source positions")
    same = np.flatnonzero(c == width)
    extra = np.flatnonzero(c != width)
    count = maxwidth // width
    if len(same) <= count:
        return Parts(p, w, c)
    # Choose the earliest exact tie first and retain original source order for the DP.
    order = np.argsort(-p[same], axis=0, kind="stable")[:count]
    loc = np.vstack((same[order], np.broadcast_to(extra[:, None], (len(extra), d))))
    # Sort only equal-size cells so that all questions have the same cost vector.
    loc[:count].sort(axis=0)
    cost = np.r_[np.full(count, width, "i"), c[extra], np.int32(maxwidth + 1)]
    if not np.all(c[loc] == cost[:-1, None]):
        raise ArithmeticError("Cost changed during compression")
    psmall = np.vstack([np.take_along_axis(p, loc, axis=0), np.zeros(d)])
    keep = np.take_along_axis(w, loc, axis=0)
    residual = np.maximum(0, w.sum(0) - keep.sum(0))
    if (residual <= 0).any():
        raise ValueError("Strictly positive probabilities required for the transfer")
    return Parts(psmall, np.vstack((keep, residual)), cost, loc)


def three_levels(limits, d):
    caps = np.asarray(limits, dtype="i")
    if caps.shape != (3,) or not np.all(np.diff(caps) > 0) or not 1 <= caps[0] <= caps[-1] <= 2048:
        raise ValueError("Three increasing positive integral budgets required")
    return np.broadcast_to(caps[:, None], (3, d))


def all_views(p, cost, caps, cells=False):
    """Solve only from predictions, costs and the word limits. Keys enter downstream."""
    p = np.asarray(p, float)
    n, d = p.shape
    hard = three_levels(caps, d)
    bound = 4 * hard
    cost = np.asarray(cost, "i")
    if not np.isfinite(p).all() or p.min() <= 0 or p.max() >= 1:
        raise ValueError("Expected finite interior probabilities")
    data = shorten(p, cost, int(bound[-1, 0])) if cells else Parts(p, weight(p), cost)
    c, w = data.cost, data.w
    fixed = profile(w, c, hard)
    bill = valid(fixed, c, hard.sum(1), hard).sum(1)
    result = {"fixed": fixed}
    for name in OTHER[1:]:
        lock = reserve(data.p, fixed) if name == "reserve" else None
        gamma = {"log": 0.0, "sum": 0.0, "half": 0.5}.get(name, 1.0)
        merit = data.p if name == "sum" else w
        winner, paths, _, _ = trajectory(merit, c, bill, bound, gamma, lock)
        result[name] = np.stack([s.mask for s in paths[winner]])
    table = Local(w, c, fixed[0], int(bound[0, 0]))
    for name, spec in RULES.items():
        z = np.empty_like(fixed)
        z[0] = table.assign(spec, bill[0])[0]
        for t in (1, 2):
            z[t] = priced(w, c, bound[t], bill[t], 1.0, z[t - 1].astype("i")).mask
        result[name] = z
    out = {}
    for key in NAMES:
        mask = data.scatter(result[key], n)
        uses = valid(mask, cost, bill, hard if key == "fixed" else bound)
        if not np.array_equal(uses, c @ result[key]):
            raise ArithmeticError("Mismatched display words")
        out[key] = mask
    return out, bill
