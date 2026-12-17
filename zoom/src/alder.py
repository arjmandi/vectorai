"""Threshold integration for the expected value of a batch of replies."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr

from .cedar import choose, experiment
from .guten import check
from .native import extension

EMPTY = np.empty(0, "d")
KINDS = ("sort", "merge", "enclose")
BINS = (8, 128, 4096)
COUNTS = ("plan", "fallback", "extra", "intervals", "probes", "comparisons", "events")


@dataclass(frozen=True)
class Result:
    low: np.ndarray
    high: np.ndarray
    stats: np.ndarray

    @property
    def plan(self):
        return self.stats[:, 0]

    @property
    def unresolved(self):
        return self.stats[:, 1].astype(bool)

    def verify(self, price, exact=None, continuous=False):
        a, b = self.low, self.high
        size, n = a.shape
        z = self.stats
        check(z.shape == (size, len(COUNTS)) and z.dtype.kind == "i" and (z[:, 1:] >= 0).all())
        check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all())
        check((a <= b + 1e-12).all() and (a >= 0).all() and (a <= 1 + 1e-11).all())
        check((z[:, 1] <= 1).all() and (self.plan < n).all())
        check(
            np.array_equal(
                self.plan == -1, self.unresolved if continuous else np.zeros(len(a), bool)
            )
        )
        if exact is not None:
            check(a.shape == exact.shape and np.isfinite(exact).all())
            check(np.all(a <= exact + 1e-10) and np.all(b >= exact - 1e-10))
            if not continuous:
                check(np.array_equal(self.plan, choose(exact, price)))
        is_bound = (z[:, 3] > 0) & ~self.unresolved
        if is_bound.any():
            rows = np.flatnonzero(is_bound)
            which = self.plan[rows]
            above = b[rows] - np.arange(n) * price
            above[np.arange(len(rows)), which] = -np.inf
            check(np.all(a[rows, which] - price * which > above.max(1) + 1e-10))
        return self


def calculate(kind, query, rule, m, budget=None):
    """m=0 means continuous observations. An undecided continuous count is -1."""
    check(kind in KINDS and (m > 0 or kind == "enclose" and m == 0))
    if kind == "sort":
        x = query.evaluate(rule.signal, rule.credit, m)
        info = np.zeros((len(x), len(COUNTS)), "i8")
        info[:, 0] = choose(x, rule.price)
        info[:, -1] = m * (x.shape[1] - 1)
        return Result(x, x, info)
    law = experiment(rule.signal, m)[0] if m else EMPTY
    if budget is None:
        budget = 64 if m else 256
    return Result(
        *extension("alder").run(
            query.pending,
            query.paid,
            law,
            rule.signal,
            rule.credit,
            rule.price,
            budget,
            kind == "merge",
        )
    )


def quadrature(p, paid, signal, credit):
    """Integrate the full survival product independently in log-score coordinates."""
    p = np.asarray(p, float)
    check(p.ndim == 1 and len(p) > 1 and (p > 0).all() and signal > 0)
    floor = np.maximum(p * credit, paid)
    check((floor > 0).all())
    start = np.log(floor[1:])
    center = np.log(p[:-1]) - signal * signal / 2

    def integrand(z):
        survival = ndtr((center - z) / signal)
        any_present = -np.expm1(np.cumsum(np.log1p(-survival)))
        return np.where(z >= start, any_present * np.exp(z), 0.0)

    end = max(float(start.max()), float(center.max() + signal * (14 + signal)))
    with np.errstate(divide="ignore"):
        result, error = quad_vec(
            integrand,
            float(start.min()),
            end,
            points=np.unique(start).tolist(),
            epsabs=2e-12,
            epsrel=2e-12,
            limit=1000,
        )
    check(error < 5e-10 and np.isfinite(result).all())
    return floor + np.r_[0.0, result], error


def segment(mass, a, b, cap):
    """Independent derivation of the sharp interval bounds from three scalar summaries."""
    u, v, z = map(lambda t: np.asarray(t, float), (a, b, mass))
    check(u.shape == v.shape == z.shape and u.ndim == 1 and len(u) > 0)
    check(cap > 0 and (u <= 1).all() and (v >= 0).all() and (u >= v).all() and (z >= 0).all())
    if not np.isfinite(cap):
        check((v == 0).all() and (z[u == 0] == 0).all())
        high = z.sum()
        stop = np.divide(z, u, out=np.zeros_like(z), where=u > 0)
    else:
        check((z >= v * cap - 1e-12).all() and (z <= u * cap + 1e-12).all())
        high = cap * (1 - np.prod(1 - z / cap))
        stop = np.divide(z - cap * v, u - v, out=np.zeros_like(z), where=u > v)
    points = np.unique(np.r_[0.0, np.clip(stop, 0, cap)])
    if np.isfinite(cap):
        points = np.unique(np.r_[points, cap])
    low = 0.0
    for left, right in zip(points[:-1], points[1:], strict=True):
        survival = np.where(stop > (left + right) * 0.5, u, v)
        low += (right - left) * (1 - np.prod(1 - survival))
    check(low <= high + 2e-12)
    return float(low), float(high)
