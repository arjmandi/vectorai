"""Simultaneous price bounds for a menu of questions sharing one word cost."""

from operator import index

import numpy as np

from .native import extension
from .path_project import corrective
from .show_evidence import add_best, optimize, ordered_view


class Menu:
    def __init__(self, p, q, w):
        self.p = np.ascontiguousarray(p, dtype=float)
        self.q = np.ascontiguousarray(q, dtype=float)
        self.w = np.ascontiguousarray(w, dtype=float)
        if self.p.ndim != 2 or self.q.shape != self.p.shape or self.w.shape != (self.p.shape[1],):
            raise ValueError("Check layout")
        self.n = len(self.p)
        u = np.arange(self.n, dtype=np.int32)
        down = np.diff(self.prefix(u))
        up = np.diff(self.prefix(u[::-1]))[::-1]
        self.share = (down + up) * 0.5
        if abs(self.share.sum() - self.w[np.any(self.p > 0, axis=0)].sum()) > 1.0e-9 * max(
            self.w.sum(), 1
        ):
            raise ArithmeticError("Lost probability")

    def prefix(self, order, weight=1.0):
        x = np.asarray(order)
        if (
            weight != 1.0
            or x.shape != (self.n,)
            or x.dtype.kind not in "iu"
            or (x >= self.n).any()
            or (x < 0).any()
        ):
            raise ValueError("Check order or mixing weight")
        return extension("claim_mixture").prefix(self.p, self.q, self.w, x)

    def releases(self, cost, *, tol=1.0e-6, steps=128, log=None):
        it = corrective(self, cost, tol, index(steps))
        top = None
        for proof, moves, peak, norm in it:
            if log is not None:
                log.append(
                    dict(
                        step=proof.step,
                        maximum=proof.maximum,
                        raw=proof.raw,
                        moves=moves,
                        knots=len(proof.rates),
                        peak=peak,
                        norm=norm,
                    )
                )
            if top is None or top.maximum > proof.maximum:
                top = proof
        return top


def render(law, proof, cost, caps, rule):
    c = np.asarray(cost)
    b = np.asarray(caps)
    if rule == "price":
        costs = np.r_[0, np.cumsum(c[proof.order])][proof.cuts]
        loc = np.searchsorted(costs, b, side="right") - 1
        return np.argsort(proof.order)[None, :] < proof.cuts[loc, None]
    if rule == "greedy":
        return ordered_view(proof.order, c, b)
    if rule not in ("sum", "sum_reverse", "sum_single"):
        raise ValueError("Check price readout")
    return optimize(lambda k, locks: add_best(proof.credit, c, k, locks)[1], b, law.n, rule)
