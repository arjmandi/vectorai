"""Score distributions over locations from a pagewise map of exact visibility."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .caraway_scope import Scope
from .guten import WIDTHS, check
from .native import extension

METHODS = ("binary", "page", "identity", "windows", "screens", "coarse", "complete")
MAIN = METHODS[-1]
KIND = dict(page=0, windows=1, screens=2, coarse=3, complete=3, identity=4)


def hull(b, guard):
    j = np.arange(len(b.counts))
    start = b.words[:, 0, 0]
    end = b.words[j, b.counts - 1, 1]
    a = guard.left[start]
    z = guard.right[end]
    check((a <= start).all() and (end <= z).all() and (z - a >= b.cost).all())
    return np.column_stack([a, z]).astype("i")


def interior(b, page):
    return hull(b, Scope.make(page.bits, "wide"))


def starts(outer, h):
    """Integer support intervals of every width on the grid with origin zero."""
    check(h in (1, 16) and outer.ndim == 2 and outer.shape[1] == 2)
    a, z = outer.astype("i8").T
    check((a >= 0).all() and (a < z).all())
    x = np.asarray(WIDTHS)
    low = (z[:, None] - x + h - 1) // h
    high = np.broadcast_to((a[:, None] + h) // h, low.shape)
    return low, np.maximum(high, low)


@dataclass
class Reply:
    grad: np.ndarray
    hessian: np.ndarray
    prob: np.ndarray
    stats: np.ndarray

    @property
    def loss(self):
        return float(self.stats[:, :2].sum())


class Response:
    """One immutable observation geometry reused during fitting. Null outcomes have zero columns."""

    def __init__(self, ptr, support, outer):
        check(ptr.ndim == support.ndim == 1 and outer.shape == (len(support), 2))
        check(ptr.dtype.kind in "iu" and support.dtype.kind in "iu" and outer.dtype.kind in "iu")
        check(ptr[0] == 0 and ptr[-1] == len(support) and (ptr[:-1] <= ptr[1:]).all())
        check((support > 0).all() and (support < 65536).all())
        check((outer >= 0).all() and (outer <= 10**8).all() and (outer[:, 1] > outer[:, 0]).all())
        self.ptr = ptr.astype("i")
        self.support = support.astype("i")
        self.outer = outer.astype("i")
        self.compiled = {}

    def solver(self, step):
        if step not in self.compiled:
            self.compiled[step] = extension("kapok").Solver(
                self.ptr, self.support, self.outer, step
            )
        return self.compiled[step]

    def evaluate(self, method, logits, label):
        check(method in METHODS and logits.shape == label.shape == self.support.shape)
        if method == "binary":
            p = expit(logits)
            check(np.isfinite(logits).all() and ((label == 0) | (label == 1)).all())
            # No joint posterior for the binary loss. Report the product probability of no hits.
            index = np.repeat(np.arange(len(self.ptr) - 1), np.diff(self.ptr))
            costs = np.logaddexp(0.0, logits * (1.0 - 2.0 * label))
            n = len(self.ptr) - 1
            base = np.bincount(index, costs, minlength=n)
            empty = np.exp(-np.bincount(index, np.logaddexp(0.0, logits), minlength=n))
            check((np.bincount(index, label, minlength=n) <= 1).all())
            return Reply(p - label, p * (1.0 - p), p, np.column_stack([base, np.zeros(n), empty]))
        model = self.solver(16 if method == "coarse" else 1)
        return Reply(*model.apply(logits, label, KIND[method]))
