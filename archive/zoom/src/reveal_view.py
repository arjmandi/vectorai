"""Convert two semantic reward estimates into a continuous, immutable reading history."""

from dataclasses import dataclass

import numpy as np

from .accounts import field
from .reveal import Schedule, Session

NODES = np.array([0.0, 1 / 3, 2 / 3, 1.0])


def terms(scope, site, pair, target, fee):
    """Charge each newly opened run. Recover the preferred independent ratio as a price."""
    if target <= 0 or fee < 0 or not np.isfinite([target, fee]).all():
        raise ValueError("Check reference amount and excerpt fee")
    # Cap the cost of the first run for documents with very little predicted mass.
    fee = min(fee, 0.5 * (site.sum() + pair.sum()))
    b = site - fee
    g = pair + fee
    x, y = scope.coefficients(b, g)
    den = field(np.ones(len(x)), x, y)
    density = np.sort(den)[::-1]
    pressure = np.max(np.cumsum(density) / (target + np.arange(1, len(x) + 1)))
    price = max(pressure, 1e-5)
    return b / price - 1, g / price, price


@dataclass(frozen=True)
class Plan:
    early: float = 18
    late: float = 100
    fee: float = 1.0
    emphasis: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite(list(vars(self).values())).all()
            or self.emphasis <= 0
            or self.early <= 0
            or self.late < self.early
            or self.fee < 0
        ):
            raise ValueError("Invalid reading plan")

    def build(self, scope, first, second, static=False):
        a, b, lo = terms(
            scope, *(second if static else first), self.early, (0.6 if static else 0.12) * self.fee
        )
        c, d, hi = terms(scope, *second, self.late, 0.6 * self.fee)
        n = len(a)
        u = np.column_stack([-np.ones(n), self.emphasis * a, c, np.ones(n)])
        g = np.column_stack([np.zeros(n - 1), self.emphasis * b, d, np.zeros(n - 1)])
        return Session(NODES, u, g, scope.right, scope.left), [lo, hi]


def direct(s, hold):
    a, _ = s.choose(s.knots[1])
    b, _ = s.choose(s.knots[2], a if hold else None)
    if hold and np.any(a & ~b):
        raise ArithmeticError("Dropped a required word")
    return a, b


def greedy(s):
    a, b = direct(s, True)
    x = np.where(a, s.knots[1], np.where(b, s.knots[2], 1.0))
    return Schedule(x, s.value(x))


def display(plan, cap=True):
    return [plan.show(NODES[1], 48 if cap else None), plan.show(NODES[2], 144 if cap else None)]


def runs(ids):
    if not len(ids):
        return 0
    return 1 + int(np.sum(np.diff(ids) > 1))


def changed(a, b):
    return sum(
        len(np.setxor1d(x, y, assume_unique=True))
        for x, y in zip(display(a), display(b), strict=True)
    )
