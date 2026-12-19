"""Conditional value of one local specialist response, with complementary purchases."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .native import extension


def positions(x):
    v = np.asarray(x)
    if v.ndim != 1 or (v.size and (v.dtype.kind not in "iu" or v.min() < 0 or v.max() > 2**31 - 1)):
        raise ValueError("Check integral positions")
    return np.ascontiguousarray(v, dtype="i")


class Windows:
    """A marker depends on all reads in a nonempty half-open interval of this work list."""

    def __init__(self, n, lower, upper):
        self.n = index(n)
        self.lo = positions(lower)
        self.hi = positions(upper)
        if (
            self.n < 0
            or self.lo.shape != self.hi.shape
            or (self.lo >= self.hi).any()
            or (self.hi > self.n).any()
        ):
            raise ValueError("Invalid working set")

    def ready(self, reads):
        v = np.asarray(reads)
        if v.shape != (self.n,) or v.dtype != bool:
            raise ValueError("Expected the purchased work")
        missed = np.r_[0, np.cumsum(~v)]
        return missed[self.hi] == missed[self.lo]

    def assign(self, reward, cap):
        credit = np.ascontiguousarray(reward, float)
        paid, best, count, _ = extension("marker_buy").buy(
            self.n, index(cap), self.lo, self.hi, credit
        )
        achieved = credit[self.ready(paid)].sum()
        if (
            paid.sum() != count
            or count > cap
            or abs(achieved - best) > 1e-10 * max(1.0, np.abs(credit).sum())
        ):
            raise ArithmeticError("Incorrect purchase")
        return paid

    def shares(self, credit):
        """Fractional opportunity attributed to each covering window, used only for comparison."""
        amount = credit / (self.hi - self.lo)
        total = np.bincount(self.lo, amount, minlength=self.n + 1) - np.bincount(
            self.hi, amount, minlength=self.n + 1
        )
        return total.cumsum()[:-1]


@dataclass
class Certificate:
    reads: np.ndarray
    gain: np.ndarray
    price: float
    positives: float
    reports: float
    hits: float
    lower: float
    upper: float
    steps: int
    curve: list


class Channel:
    """Rows are markers, columns are disjoint local responses. Only one response per marker is read."""

    def __init__(self, true, false):
        t, f = np.asarray(true, float), np.asarray(false, float)
        if (
            t.ndim != 2
            or t.shape != f.shape
            or min(t.shape) < 1
            or not np.isfinite(t + f).all()
            or min(t.min(), f.min()) < 0
        ):
            raise ValueError("Check signal model")
        mass = t + f
        if not np.all(np.abs(mass.sum(1) - 1) <= 1e-9):
            raise ValueError("Expected joint probabilities")
        self.true = t
        self.false = f
        self.mass = mass
        self.prior = t.sum(1)
        self.positives = float(self.prior.sum())

    def value(self, price):
        if not np.isfinite(price) or not 0 <= price <= 1:
            raise ValueError("Check acceptance price")
        accept = self.prior >= price
        before = accept * (self.prior - price)
        delta = self.true - price * self.mass
        after = (np.maximum(delta, 0.0)).sum(1)
        return np.maximum(after - before, 0.0)

    def rates(self, price, released):
        signal = self.true >= price * self.mass
        tp = np.where(
            released, (self.true * signal).sum(1), self.prior * (self.prior >= price)
        ).sum()
        selected = np.where(released, (self.mass * signal).sum(1), self.prior >= price).sum()
        return float(tp), float(selected)

    def plan(self, work, cap, tolerance=1.0e-10, limit=40):
        if (
            self.positives <= 0
            or len(self.prior) != len(work.lo)
            or not np.isfinite(tolerance)
            or tolerance < 0
            or limit < 1
        ):
            raise ValueError("Check objective")
        price = 0.0
        high = 0.5
        samples = []
        best = None
        for step in range(1, limit + 1):
            credit = self.value(price)
            reads = work.assign(credit, cap)
            visible = work.ready(reads)
            tp, selected = self.rates(price, visible)
            ratio = tp / (self.positives + selected)
            excess = tp - price * (self.positives + selected)
            direct = (
                np.maximum(self.prior - price, 0.0).sum()
                + credit[visible].sum()
                - price * self.positives
            )
            if abs(direct - excess) > 1e-8 * max(1.0, self.positives) or ratio < price - 1e-9:
                raise ArithmeticError("The ratio iteration lost an incumbent")
            high = min(high, price + max(0.0, excess) / self.positives)
            if high < ratio - 1e-9:
                raise ArithmeticError("Contradictory purchase bound")
            samples.append(
                (price, ratio, high, tp, selected, excess, int(reads.sum()), int(visible.sum()))
            )
            best = Certificate(
                reads,
                credit,
                price,
                self.positives,
                selected,
                tp,
                2 * ratio,
                2 * max(ratio, high),
                step,
                samples,
            )
            if best.upper - best.lower <= tolerance or ratio <= price:
                break
            price = float(ratio)
        return best
