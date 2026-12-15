"""Every address at every zoom, including decision uncertainty for near-optimal plans."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .reveal import Schedule
from .reveal_bounds import Approximation


def guard(session, tolerance=1e-8, after=32):
    """Pay for shape checks only when the frontier has grown past the trigger."""
    t, value, cells, peak, pieces, lo, hi, saved, calls = extension("reveal_audit").schedule(
        *session.args, tolerance, after
    )
    if not np.isfinite([value, lo, hi]).all() or hi - lo > tolerance * len(t) + 1e-12:
        raise ArithmeticError("Invalid accumulated error")
    return Approximation(Schedule(t, value, cells, peak, pieces), lo, hi, saved, calls, 0)


@dataclass
class Range:
    earliest: np.ndarray
    latest: np.ndarray

    def covers(self, path, slack=1e-9):
        x = np.asarray(path)
        return bool(np.all((x >= self.earliest - slack) & (x <= self.latest + slack)))

    def screen(self, t, cap=None):
        """Return guaranteed and possible addresses. Keep tied events atomic."""
        if not 0 <= t <= 1 or (
            cap is not None and (not isinstance(cap, (int, np.integer)) or cap < 0)
        ):
            raise ValueError("Check screen and cap")
        a, b = self.earliest, self.latest
        inside = b <= t
        possible = a <= t
        if cap is not None and cap < len(a):
            if cap == 0:
                return np.zeros(len(a), bool), np.zeros(len(a), bool)
            # The first excluded event is the (cap+1)-st order statistic.
            inside &= b < np.partition(a, cap)[cap]
            possible &= a < np.partition(b, cap)[cap]
        return inside, possible

    @property
    def unresolved(self):
        # The integral of the fraction of uncertain word decisions on the raw slider.
        return float(np.mean(self.latest - self.earliest))

    def peak(self):
        # Intervals [a,b) may be empty. Endpoints at the same time count as one group.
        v = np.unique(self.earliest)
        return int(
            np.max(
                np.searchsorted(np.sort(self.earliest), v, side="right")
                - np.searchsorted(np.sort(self.latest), v, side="right")
            )
        )


@dataclass
class Audit:
    bands: list
    attained: float
    upper: np.ndarray
    loss_bound: float
    storage: int
    updates: int
    pieces: int
    padding: float


def audit(session, path, per_word=(0.0,), tolerance=0.0, after=32, stride=None, pad=2e-11):
    """Enclose all histories with value at least a feasible lower bound minus slack.

    Each entry in per_word is multiplied by document length. Numerical padding
    is in addition. This double precision calculation does not use directed rounding.
    """
    eps = np.ascontiguousarray(per_word, dtype="d")
    n = len(session.site)
    if eps.ndim != 1 or not 1 <= len(eps) <= 256 or np.any(eps < 0) or not np.isfinite(eps).all():
        raise ValueError("Provide nonnegative losses per word")
    if stride is None:
        stride = int(np.ceil(np.sqrt(n)))
    if (
        not isinstance(stride, (int, np.integer))
        or stride < 1
        or stride > n
        or not 0 <= pad < np.inf
    ):
        raise ValueError("Check stride and numerical padding")
    attained = session.value(path)
    padding = pad * max(n, abs(attained))
    cuts = attained - eps * n - padding
    left, right, upper, bound, storage, updates, segments = extension("reveal_audit").ranges(
        *session.args, cuts, tolerance, after, int(stride)
    )
    if (
        not np.isfinite(upper).all()
        or not np.all((0 <= left) & (left <= right) & (right <= 1))
        or np.min(upper) < attained - padding
        or bound > 2 * tolerance * n + 1e-11
    ):
        raise ArithmeticError("Invalid bounds on the optimum")
    bands = []
    for a, b in zip(left, right, strict=True):
        # Retain the known witness explicitly, also on ties at one machine ulp.
        band = Range(np.minimum(a, path), np.maximum(b, path))
        if not Range(a, b).covers(path, 1e-7):
            raise ArithmeticError("Floating-point bounds exclude the known witness")
        bands.append(band)
    return Audit(bands, attained, upper, bound, storage, updates, segments, padding)
