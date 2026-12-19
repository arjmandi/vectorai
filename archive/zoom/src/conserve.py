"""Conserve total rank gains with a scalar solver and two orthogonal projections.

ScalarGrid works with a shared finite likelihood law. It needs no learned model.
Bounded takes a proposed vector of integrals and returns a feasible projection.
Refined uses the same proposal over a nested partition of the common time axis.
"""

from dataclasses import dataclass

import numpy as np

from .brush import Drawing
from .discount_curve import discounts
from .native import extension


def project(x, lower, upper, total):
    """Project each final axis onto a box at a fixed sum by a finite active set."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 1 or not 1 <= x.shape[-1] <= 160 or not x.size:
        raise ValueError("Check number of coordinates")
    lo = np.broadcast_to(np.asarray(lower, dtype=float), x.shape)
    hi = np.broadcast_to(np.asarray(upper, dtype=float), x.shape)
    if np.any(lo > hi):
        raise ValueError("Infeasible interval")
    target = np.broadcast_to(np.asarray(total, dtype=float), x.shape[:-1])
    width = x.shape[-1]
    result = extension("conserve").project(
        x.reshape(-1, width), lo.reshape(-1, width), hi.reshape(-1, width), target.ravel()
    )
    return result.reshape(x.shape)


def matrix(value, width):
    p = np.asarray(value, float)
    if (
        p.ndim != 2
        or p.shape[1] != width + 1
        or not p.size
        or not np.isfinite(p).all()
        or np.min(p) < 0
        or np.max(abs(p.sum(1) - 1.0)) > 1.0e-11
    ):
        raise ValueError("Check probabilities with an outside option")
    return p[:, :-1]


def positions(count):
    if type(count) is not int or count < 1 or count > 1024:
        raise ValueError("Check grid")
    return np.arange(1, count + 1) / count


@dataclass(frozen=True)
class Bounded:
    initial: np.ndarray
    cap: np.ndarray
    total: np.ndarray
    base: np.ndarray

    def limits(self):
        k = self.cap.shape[1]
        return self.initial / k, (self.initial + (k - 1) * self.cap) / k

    def solve(self, value, mode="full"):
        x = np.asarray(value, float)
        if x.shape != self.cap.shape or not np.isfinite(x).all():
            raise ValueError("Invalid proposed integral")
        if mode == "full":
            return project(x, *self.limits(), self.total)
        if mode == "open_box":
            return np.clip(x, *self.limits())
        if mode == "box":
            return np.clip(x, 0.0, self.cap)
        if mode == "sum_box":
            return project(x, 0.0, self.cap, self.total)
        if mode == "offset":
            return x + (self.total - x.sum(1))[:, None] / x.shape[-1]
        raise ValueError("Unknown constraints")

    def complete(self, predicted, constant=False):
        """Correct the whole polynomial, preserving its projection and initial slope."""
        pred = np.asarray(predicted.rates, float)
        m = self.cap.shape[1]
        if pred.ndim != 3 or pred.shape[:2] != self.cap.shape or pred.shape[2] not in (1, m):
            raise ValueError("Need a constant or full-degree field")
        w = self.solve(pred.mean(2))
        if m == 1:
            return Drawing(self.initial[:, :, None].copy())
        cost = m * w - self.initial
        tail_shape = (*w.shape, m - 1)
        if constant or pred.shape[2] == 1:
            y = np.clip(cost / (m - 1), 0, self.cap)
            tail = np.broadcast_to(y[:, :, None], tail_shape)
        else:
            tail = project(pred[:, :, 1:], 0.0, self.cap[:, :, None], cost)
        return Drawing(np.concatenate((self.initial[:, :, None], tail), axis=2))


class ScalarGrid:
    def __init__(self, width, a, b, times=(1.0,), k=10):
        if type(width) is not int:
            raise ValueError("Use an integer width")
        self.grid = extension("conserve").Grid(width, a, b, discounts(k), times)
        self.width = width
        self.times = np.asarray(times, float).copy()
        self.tv = float(np.maximum(np.asarray(b, float) - np.asarray(a, float), 0).sum())

    def solve(self, prior):
        return self.grid.run(matrix(prior, self.width))

    def constraints(self, prior):
        if self.times[-1] != 1.0:
            raise ValueError("The final point must be present")
        p = matrix(prior, self.width)
        base, g, v = self.grid.run(p)
        cap = p * self.tv
        total = v[:, -1] - base
        if np.max(g - cap) > 1e-10 or np.min(total) < -1e-10 or not np.isfinite(v).all():
            raise ArithmeticError("Inconsistent totals")
        return Bounded(np.clip(g, 0.0, cap), cap, np.maximum(total, 0.0), base)

    def partition(self, prior):
        if not np.array_equal(self.times, positions(len(self.times))):
            raise ValueError("Require a regular grid")
        p = matrix(prior, self.width)
        base, _, v = self.grid.run(p)
        return v - base[:, None], p * self.tv


@dataclass(frozen=True)
class Refined:
    proposal: Drawing
    cells: np.ndarray
    signed: np.ndarray
    legal: np.ndarray
    change: np.ndarray
    truth_sum: np.ndarray

    def read(self, times, mode="signed"):
        """Get rates and gains. Initial and final points use the right and left cell."""
        x = np.asarray(times, float)
        if x.ndim != 1 or not len(x) or not np.all((0 <= x) & (x <= 1)):
            raise ValueError("Invalid probes")
        n = self.change.shape[1]
        ix = np.minimum((x * n).astype(int), n - 1)
        ds = x - ix / n
        if mode == "signed":
            shift = self.change[:, ix]
            lag = np.cumsum(self.change, axis=1) - self.change
            return (
                self.proposal.gradient(x) + shift[..., None],
                self.proposal.trajectory(x) + (lag[:, ix] / n + shift * ds)[..., None],
            )
        if mode not in ("mean", "legal"):
            raise ValueError("Check solver")
        fields = self.legal if mode == "legal" else self.cells
        lag = fields.cumsum(1) - fields
        return fields[:, ix], lag[:, ix] / n + fields[:, ix] * ds[None, :, None]


def refine(proposal, trajectory, cap):
    """One exact total for each endpoint, excluding t=0 where every gain is zero."""
    y = np.asarray(trajectory, float)
    cap = np.asarray(cap, float)
    if (
        y.ndim != 2
        or cap.ndim != 2
        or y.shape[0] != cap.shape[0]
        or cap.shape != proposal.rates.shape[:2]
        or np.any(cap < 0)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Check trajectory and caps")
    count = y.shape[1]
    x = positions(count)
    z = proposal.trajectory(x)
    mean = np.diff(z, axis=1, prepend=0.0) * count
    total = np.diff(y, axis=1, prepend=0.0) * count
    shift = (total - mean.sum(2)) / cap.shape[1]
    legal = project(mean, 0.0, cap[:, None, :], total)
    return Refined(proposal, mean, mean + shift[:, :, None], legal, shift, y)
