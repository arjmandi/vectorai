"""Show enough whole spans to cover a random set of requirements.

For a fixed posterior, solve all requested hard budgets in O(length * max budget).
All public methods use at-most allowances. No ground-truth labels are needed.
"""

from dataclasses import dataclass

import numpy as np

from .native import extension


def integers(x, lower, upper, size=None):
    v = np.asarray(x)
    if (
        v.ndim != 1
        or not v.size
        or v.dtype.kind not in "iu"
        or (size is not None and len(v) != size)
        or np.any(v < lower)
        or np.any(v > upper)
    ):
        raise ValueError("Invalid integer vector")
    return np.ascontiguousarray(v, dtype=np.int32)


def probability(x):
    v = np.asarray(x)
    if v.ndim != 1 or not v.size or v.dtype.kind not in "fiu" or not np.all((0 <= v) & (v < 1)):
        raise ValueError("Expected finite probabilities below one")
    return np.ascontiguousarray(v, dtype=float)


def gap_best(p, q, cost, caps, lock=None):
    """Direct predecessor DP. Allows negative association too."""
    p, q = probability(p), probability(q)
    if p.shape != q.shape:
        raise ValueError("Both transitions are needed at every site")
    c = integers(cost, 1, 2**31 - 1, len(p))
    k = integers(caps, 0, 2**31 - 1)
    k = np.minimum(k, min(int(c.sum(dtype=np.int64)), 2**31 - 1))
    m = np.zeros(len(p), np.int32) if lock is None else integers(lock, -1, 1, len(p))
    return Plan(*extension("claim_gap").run(p, q, c, m, k))


@dataclass
class Plan:
    log_mass: np.ndarray
    shown: np.ndarray
    visits: int
    pushed: int
    peak: int


@dataclass
class Curve:
    costs: np.ndarray
    log_mass: np.ndarray
    shown: np.ndarray
    log_price: np.ndarray

    def open(self, price):
        if not np.isfinite(price) or price < 0:
            raise ValueError("Nonnegative finite price required")
        idx = len(self.costs) - 1 if price == 0 else int(np.sum(self.log_price > np.log(price)))
        return self.shown[idx].copy()


def turn(y, x, z, c):
    """log slope of the chord from (x,exp(y)) to (c,exp(z))."""
    if z <= y:
        return -np.inf
    return z + np.log(-np.expm1(y - z)) - np.log(c - x)


class Requirements:
    def __init__(self, after_zero, after_one, cost):
        self.p = probability(after_zero)
        self.q = probability(after_one)
        self.n = len(self.p)
        if self.q.shape != self.p.shape or np.any(self.p > self.q):
            raise ValueError("Conditional probabilities must be nondecreasing")
        self.cost = integers(cost, 1, 2**31 - 1, self.n)
        self.total = int(np.sum(self.cost, dtype=np.int64))

    def marginal(self):
        y = 0.0
        m = np.empty(self.n)
        for t, (p, q) in enumerate(zip(self.p, self.q, strict=True)):
            y = p + (q - p) * y
            m[t] = y
        return m

    def evidence(self, shown):
        """Independent forward probability evaluator for one or more complete views."""
        a = np.asarray(shown)
        if a.dtype.kind != "b" or a.ndim < 1 or a.shape[-1] != self.n:
            raise ValueError("Expected a complete display mask")
        w = np.zeros(a.shape[:-1])
        y = np.zeros_like(w)
        for i, (p, q) in enumerate(zip(self.p, self.q, strict=True)):
            y = p + (q - p) * y
            w += np.where(a[..., i], 0, np.log1p(-y))
            y = np.where(a[..., i], y, 0.0)
        return w

    def best(self, caps, lock=None, prune=True):
        """A lock of -1 hides a span, 0 leaves it free, 1 requires its inclusion."""
        k = integers(caps, 0, 2**31 - 1)
        k = np.minimum(k, min(self.total, 2**31 - 1))
        m = np.zeros(self.n, np.int32) if lock is None else integers(lock, -1, 1, self.n)
        return Plan(*extension("claim_mask").run(self.p, self.q, self.cost, m, k, bool(prune)))

    def nested(self, caps, reverse=False, prune=True):
        """Lexicographic protection of previous views. The opposite direction fixes broad views first."""
        k = integers(caps, 0, 2**31 - 1)
        if np.any(np.diff(k) < 0):
            raise ValueError("Caps must not decrease")
        x = np.zeros(self.n, np.int32)
        h = np.zeros((len(k), self.n), bool)
        y = np.empty(len(k))
        visits = pushed = peak = 0
        for i in np.argsort(-k if reverse else k, kind="stable"):
            a = self.best([k[i]], x, prune)
            y[i], h[i] = a.log_mass[0], a.shown[0]
            x[:] = np.where(h[i], 0, -1) if reverse else h[i]
            visits += a.visits
            pushed += a.pushed
            peak = max(peak, a.peak)
        return Plan(y, h, visits, pushed, peak)

    def prices(self, prune=True):
        """All price-optimal distinct views, breaking exact indifference toward lower spend."""
        if self.total > 1000000 or (self.total + 1) * self.n > 100000000:
            raise ValueError("use best(caps) for a subset of budget columns")
        a = self.best(np.arange(self.total + 1), prune=prune)
        spent = a.shown @ self.cost.astype(np.int64)
        points = []
        # A non-record at a higher price cannot be optimal. Repeated budgets share a purchase.
        for b, t in enumerate(spent):
            if t != b or (points and a.log_mass[b] <= a.log_mass[points[-1]]):
                continue

            def price(i, j=b):
                return turn(a.log_mass[i], i, a.log_mass[j], j)

            while len(points) >= 2 and price(*points[-2:]) <= price(points[-1]):
                points.pop()
            points.append(b)
        rates = np.array(
            [
                turn(a.log_mass[i], i, a.log_mass[j], j)
                for i, j in zip(points[:-1], points[1:], strict=True)
            ]
        )
        return Curve(np.array(points), a.log_mass[points], a.shown[points], rates)
