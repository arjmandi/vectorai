"""Training attribution for a rank-based reader that may replace its opening answer.

The variables are additional *purchases*, not independently relevant sources.
No score from this module is provided to a deployed decision maker.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Branch:
    selected: np.ndarray
    utility: np.ndarray
    outside: np.ndarray

    def evaluate(self, t):
        n, m = self.selected.shape
        remaining = self.outside.copy()
        p = (1 - t) ** np.arange(m)
        delta = np.empty((n, m))
        for j in reversed(range(m)):
            effect = np.where(self.selected[:, j], self.utility[:, j] - remaining, 0)
            delta[:, j] = effect * p[j]
            remaining += t * effect
        return remaining, delta


class Game:
    """Strictly higher scores win, with ties going to the smaller original rank."""

    def __init__(self, scores, utility, first, opening, baseline):
        self.z = z = np.asarray(scores, dtype=float)
        self.u = u = np.asarray(utility, dtype=float)
        self.j = j = np.asarray(first)
        self.w = w = np.asarray(opening, dtype=float)
        self.v = v = np.asarray(baseline, dtype=float)
        if z.ndim != 2 or not z.size or z.shape != u.shape:
            raise ValueError("Incompatible recorded scores")
        self.n, self.m = z.shape
        if (
            j.shape != (self.n,)
            or j.dtype.kind not in "iu"
            or j.min() < 0
            or j.max() >= self.m
            or w.shape != j.shape
            or v.shape != j.shape
            or not np.isfinite(z).all()
            or np.any(~np.isfinite(w) & (w != -np.inf))
            or any(not np.isfinite(y).all() or y.min() < 0 or y.max() > 1 for y in (v, u))
        ):
            raise ValueError("Invalid opening or out-of-range utility")
        self.i = i = np.arange(self.n)
        order = np.argsort(-z, axis=1, kind="stable")
        self.rank = order[order != j[:, None]].reshape(self.n, self.m - 1)
        self.before = self.branch(w, v)
        self.after = self.branch(z[i, j], u[i, j])

    def branch(self, lead, credit):
        scores = np.take_along_axis(self.z, self.rank, 1)
        active = (scores > lead[:, None]) | (
            (scores == lead[:, None]) & (self.rank < self.j[:, None])
        )
        return Branch(active, np.take_along_axis(self.u, self.rank, 1), credit)

    def value(self, bought):
        """Actual discrete response, also used as an independent enumeration reference."""
        mask = np.asarray(bought)
        if mask.dtype != bool or mask.shape != self.z.shape:
            raise ValueError("Check purchase mask")
        z = np.where(mask, self.z, -np.inf)
        q = self.i[~mask[self.i, self.j]]
        z[q, self.j[q]] = self.w[q]
        h = np.where(mask.any(1), z.argmax(1), self.j)
        return np.where(mask[self.i, h], self.u[self.i, h], self.v)

    def field(self, t):
        """Value V(t1) and the vector of all partial derivatives in O(N) after sorting."""
        if not 0 <= t <= 1:
            raise ValueError("Interpolation point outside [0,1]")
        a, da = self.before.evaluate(t)
        b, db = self.after.evaluate(t)
        out = np.empty_like(self.z)
        np.put_along_axis(out, self.rank, (1 - t) * da + t * db, 1)
        out[self.i, self.j] = b - a
        return (1 - t) * a + t * b, out

    def price(self, end=1.0, count=None):
        """Path average, with the right limit at zero. The default rule is polynomial-exact."""
        if not 0 <= end <= 1:
            raise ValueError("Invalid path length")
        if not end:
            return self.field(0.0)[1]
        k = (self.m + 1) // 2 if count is None else count
        points, weights = np.polynomial.legendre.leggauss(k)
        out = np.zeros_like(self.z)
        for t, w in zip(points, weights, strict=True):
            out += (0.5 * w) * self.field(0.5 * end * (1 + t))[1]
        if 2 * k >= self.m:
            expected = self.field(end)[0] - self.v
            if np.max(abs(out.sum(1) * end - expected)) > 1e-10:
                raise ArithmeticError("Integral failed to match full change")
        return out
