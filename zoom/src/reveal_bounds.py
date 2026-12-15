"""Two different safeguards for a large frontier of continuous reading decisions."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .reveal import Schedule


@dataclass
class Approximation:
    plan: Schedule
    negative: float
    positive: float
    eliminated: int
    reductions: int
    pinned: int

    @property
    def loss_bound(self):
        return self.positive - self.negative

    def audit(self, session, slop=1e-8):
        true = session.value(self.plan.release)
        lower = self.plan.utility + self.negative
        upper = self.plan.utility + self.positive
        if not lower - slop <= true <= upper + slop:
            raise ArithmeticError("Traceback outside the computed envelope")
        return true, upper


def interval(session, divisions=4):
    return extension("reveal_bounds").bounds(*session.args, divisions)


def contract(session, tolerance=1e-8, after=24, divisions=0, center=True):
    """Charge at most the specified error per site in real arithmetic.

    The stored plan's numerical value is an estimate. Use audit to recompute the
    returned path's actual utility, and for its upper bound on the optimum.
    """
    t, v, lo, hi, work, peak, cells, saved, changes, fixed = extension("reveal_bounds").solve(
        *session.args, divisions, tolerance, after, center
    )
    if not np.isfinite([v, lo, hi]).all() or hi - lo > tolerance * len(t) + 1e-12:
        raise ArithmeticError("Invalid accumulated error")
    return Approximation(Schedule(t, v, cells, peak, work), lo, hi, saved, changes, fixed)
