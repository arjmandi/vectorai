"""A continuum of semantic objectives with one irreversible reveal time per source word."""

from dataclasses import dataclass

import numpy as np

from .native import extension


def _values(x):
    a = np.ascontiguousarray(x, dtype="d")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite coefficient")
    return a


def _times(when, minimum=1e-10):
    t = _values(when)
    if t.ndim != 1 or len(t) < 2 or t[0] != 0 or t[-1] != 1 or np.any(np.diff(t) < minimum):
        raise ValueError("Strictly ordered knots from zero through one")
    return t


def _index(k, t):
    return np.minimum(len(k) - 2, np.searchsorted(k, t, side="right") - 1)


def integral(k, v, t):
    """Integral from t_i to 1 of the i-th linearly interpolated row of v."""
    i = np.arange(len(t))
    j = _index(k, t)
    w = np.diff(k)
    areas = w * (v[:, :-1] + v[:, 1:]) * 0.5
    later = np.column_stack([np.cumsum(areas[:, ::-1], axis=1)[:, ::-1], np.zeros(len(t))])
    end = k[j + 1] - t
    y = v[i, j + 1]
    return later[i, j + 1] + end * (y + 0.5 * (v[i, j] - y) * end / w[j])


@dataclass
class Schedule:
    release: np.ndarray
    utility: float
    cells: int = 0
    peak: int = 0
    segments: int = 0

    def show(self, t=1.0, cap=None):
        """Largest set visible by this time that fits the budget. A tied event stays atomic."""
        if not 0 <= t <= 1 or (
            cap is not None and (not isinstance(cap, (int, np.integer)) or cap < 0)
        ):
            raise ValueError("Check time or word cap")
        idx = self.release <= t
        if cap is not None and idx.sum() > cap:
            cutoff = np.partition(self.release, cap)[cap]
            idx &= self.release < cutoff
        return np.flatnonzero(idx)


class Session:
    def __init__(self, knots, site, pair=None, right=None, left=None):
        self.knots = k = _times(knots)
        self.site = u = _values(site)
        if u.ndim != 2 or len(u) < 1 or u.shape[1] != len(k):
            raise ValueError("A row for each address and a column for each knot")
        n = len(u)
        self.pair = g = _values(np.zeros((n - 1, len(k))) if pair is None else pair)
        if g.shape != (n - 1, len(k)):
            raise ValueError("One coefficient per adjacent pair per knot")

        def flag(x):
            if x is None:
                return np.zeros(n - 1, bool)
            y = np.ascontiguousarray(x)
            if y.shape != (n - 1,) or y.dtype != bool:
                raise ValueError("One Boolean per edge")
            return y

        self.right = flag(right)
        self.left = flag(left)
        self.args = (k, u, g, self.right, self.left)

    def verify(self, t):
        x = _values(t)
        if x.shape != (len(self.site),) or x.min() < 0 or x.max() > 1:
            raise ValueError("Each address requires a valid release time")
        if np.any(np.diff(x)[self.right] > 0) or np.any(np.diff(x)[self.left] < 0):
            raise ValueError("Broken implication")
        return x

    def value(self, t):
        x = self.verify(t)
        y = np.maximum(x[:-1], x[1:])
        return float(
            integral(self.knots, self.site, x).sum() + integral(self.knots, self.pair, y).sum()
        )

    def coefficients(self, t):
        if not 0 <= t <= 1:
            raise ValueError("Level outside the reading session")
        j = _index(self.knots, t)
        w = (t - self.knots[j]) / (self.knots[j + 1] - self.knots[j])
        return tuple(v[:, j] * (1 - w) + v[:, j + 1] * w for v in (self.site, self.pair))

    def solve(self):
        return Schedule(*extension("reveal").continuous(*self.args))

    def free(self):
        return extension("reveal").unrestricted(*self.args)[0]

    def grid(self, levels):
        return Schedule(*extension("reveal").grid(*self.args, _times(levels, 1e-15)))

    def refine(self, per_piece=8):
        if not isinstance(per_piece, (int, np.integer)) or per_piece < 1:
            raise ValueError("Use a positive number of intervals")
        k = self.knots
        return np.r_[np.linspace(k[:-1], k[1:], per_piece, endpoint=False, axis=1).ravel(), 1.0]

    def bound(self, levels):
        """Uniform rounding of all times by a shared random quantile. Only positive slopes enter."""
        k = self.knots
        z = _times(levels, 1e-15)
        if not np.isin(k, z).all():
            raise ValueError("Include every coefficient knot")
        intervals = np.zeros(len(k) - 1)
        np.maximum.at(intervals, _index(k, z[:-1]), np.diff(z))
        penalty = intervals**2 / (8 * np.diff(k))
        return float(
            sum(
                np.maximum(0, (np.diff(v, axis=1) * penalty).max(1)).sum()
                for v in (self.site, self.pair)
            )
        )

    def choose(self, t, keep=None):
        """Pointwise optimum preserving given previously displayed words. Ties prefer omission."""
        u, g = self.coefficients(t)
        n = len(u)
        fixed = np.zeros(n, bool) if keep is None else np.asarray(keep, bool)
        if fixed.shape != (n,):
            raise ValueError("One flag per address")
        b = np.empty((n, 2), bool)
        x, y = (-np.inf if fixed[0] else 0.0), u[0]
        for j in range(1, n):
            left = not self.right[j - 1] and y > x
            right = self.left[j - 1] or y + g[j - 1] > x
            b[j] = [left, right]
            x, y = (
                (-np.inf if fixed[j] else (y if left else x)),
                u[j] + (y + g[j - 1] if right else x),
            )
        a = np.empty(n, bool)
        a[-1] = y > x
        for j in range(n - 1, 0, -1):
            a[j - 1] = b[j, int(a[j])]
        return a, max(x, y)
