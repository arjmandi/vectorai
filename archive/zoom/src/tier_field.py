"""Two-level interpolation of a rank gradient for a fixed, shared observation law."""

from dataclasses import dataclass

import numpy as np

from .flip_price import crossing


def priors(full):
    z = np.asarray(full, dtype=float)
    if (
        z.ndim != 2
        or len(z) == 0
        or z.shape[1] < 3
        or not (np.isfinite(z) & (z >= 0.0)).all()
        or np.max(abs(z.sum(1) - 1)) > 1.0e-10
    ):
        raise ValueError("Check prior and outside mass")
    return z[:, :-1]


@dataclass(frozen=True)
class Projection:
    split: np.ndarray
    high: np.ndarray
    low: np.ndarray
    upper: np.ndarray
    distance: np.ndarray
    values: np.ndarray


def project(full):
    p = priors(full)
    n, m = p.shape
    x = np.sort(p, axis=1)[:, ::-1]
    sums = np.empty((n, m + 1))
    sums[:, 0] = 0.0
    np.cumsum(x, axis=1, out=sums[:, 1:])
    cut = np.arange(1, m)
    cost = (
        sums[:, cut // 2]
        + sums[:, (cut + 1) // 2]
        + sums[:, (m + cut) // 2]
        + sums[:, (m + cut + 1) // 2]
        - 2.0 * sums[:, 1:m]
        - sums[:, [-1]]
    )
    valid = x[:, :-1] > x[:, 1:]
    valid[:, 0] |= x[:, 0] == x[:, -1]
    # A split through an equal block is unnecessary. Use the first minimizer
    # to floating-point tolerance and recompute its actual distance directly.
    cost[~valid] = np.inf
    most = cost.min(1, keepdims=True)
    split = np.argmax(cost <= most + 16 * np.finfo(float).eps * sums[:, [-1]], axis=1) + 1
    row = np.arange(n)
    high = x[row, (split - 1) // 2]
    low = x[row, (m + split - 1) // 2]
    upper = p >= x[row, split - 1][:, None]
    values = np.where(upper, high[:, None], low[:, None])
    distance = abs(p - values).sum(1)
    return Projection(split, high, low, upper, distance, values)


def knots(a, b):
    u, v = np.asarray(a, float), np.asarray(b, float)
    if u.ndim != 1 or v.shape != u.shape or not len(u) or np.any(u < 0.0) or np.any(v < 0.0):
        raise ValueError("A shared pair of observation laws is required")
    ratios = np.r_[1.0, v[(u > 0) & (v > 0)] / u[(u > 0) & (v > 0)]]
    if not np.isfinite(ratios).all() or np.any(ratios <= 0.0):
        raise ValueError("Invalid likelihoods")
    lo = np.minimum(ratios[:, None], ratios)
    hi = np.maximum(ratios[:, None], ratios)
    return np.unique(np.r_[0.0, (lo / hi).ravel()])


@dataclass(frozen=True)
class TierField:
    grid: np.ndarray
    # split, ratio, time (integral first), high or low item
    table: np.ndarray
    times: np.ndarray
    negative: np.ndarray
    positive: np.ndarray
    k: int

    @property
    def width(self):
        return len(self.table) + 1

    @classmethod
    def construct(cls, width, a, b, times=(), k=10):
        if type(width) is not int or not 2 <= width <= 160:
            raise ValueError("Invalid list width")
        ts = np.asarray(times, float)
        if ts.ndim != 1 or not ((0 <= ts) & (ts <= 1)).all():
            raise ValueError("Check progress points")
        grid = knots(a, b)
        m = width
        table = np.empty((m - 1, len(grid), len(ts) + 1, 2))
        for cut in range(1, m):
            p = np.empty((len(grid), m + 1))
            p[:, :cut] = 1.0 / m
            p[:, cut:m] = grid[:, None] / m
            p[:, m] = np.maximum(0.0, 1.0 - p[:, :m].sum(1))
            for j, t in enumerate([None, *ts]):
                x = crossing(p, a, b, k, at=None if t is None else np.full(m, t))
                table[cut - 1, :, j, 0] = x[:, :cut].mean(1) * m
                table[cut - 1, :, j, 1] = x[:, cut:].mean(1) * m
        return cls(grid, table, ts, np.asarray(a, float), np.asarray(b, float), k)

    def save(self, path):
        np.savez(
            path,
            grid=self.grid,
            table=self.table,
            times=self.times,
            negative=self.negative,
            positive=self.positive,
            k=self.k,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["grid"], f["table"], f["times"], f["negative"], f["positive"], int(f["k"]))

    def predict(self, q, *, curve=False):
        if q.upper.shape[1] != self.width:
            raise ValueError("Wrong number of candidates")
        x = q.low / np.where(q.high > 0, q.high, 1.0)
        i = np.minimum(np.searchsorted(self.grid, x, side="right"), len(self.grid) - 1)
        w = (x - self.grid[i - 1]) / (self.grid[i] - self.grid[i - 1])
        block = self.table[:, :, 1:] if curve else self.table[:, :, :1]
        left = block[q.split - 1, i - 1]
        right = block[q.split - 1, i]
        values = (left + (right - left) * w[:, None, None]) * q.high[:, None, None]
        y = np.where(q.upper[:, None, :], values[..., :1], values[..., 1:])
        return y if curve else y[:, 0]

    def estimate(self, p):
        q = project(p)
        return self.predict(q), q.distance

    def bounds(self, p, roundoff=2e-12):
        if not np.isfinite(roundoff) or roundoff < 0:
            raise ValueError("Invalid allowance for rounding")
        y, d = self.estimate(p)
        margin = (d + roundoff)[:, None]
        lo = np.maximum(y - margin, 0.0)
        hi = np.minimum(y + margin, priors(p))
        if (hi < lo).any():
            raise ArithmeticError("Empty enclosure")
        return y, lo, hi


def risky(full):
    """Diagnostic trigger, independent of teacher outputs and labels."""
    p = np.sort(priors(full), axis=1)[:, ::-1]
    if p.shape[1] < 16:
        raise ValueError("Risk check needs sixteen candidates")
    repeated = ((p[:, 3:] >= 0.001 * p[:, [0]]) & (p[:, 3:] >= 0.9999 * p[:, :-3])).any(1)
    steep = (p[:, 1] * 2 >= p[:, 0]) & (p[:, 15] * 10000 <= p[:, 0])
    return (repeated | steep) & (p[:, 0] > 0.0)


def repair(p, art, observation, table=None, tolerance=1.0e-3, route=True):
    """Use only the original network, tier table or crossing count for any given row."""
    out = np.empty_like(priors(p))
    compiled = np.zeros(len(p), bool)
    if table is not None:
        y, d = table.estimate(p)
        compiled = d <= tolerance
        out[compiled] = np.clip(y[compiled], 0.0, p[compiled, :-1])
    fallback = risky(p) & ~compiled if route else np.zeros(len(p), bool)
    if fallback.any():
        out[fallback] = crossing(p[fallback], *observation)
    predict = ~(compiled | fallback)
    if predict.any():
        out[predict] = art.draw(p[predict]).integral()
    return out, compiled, fallback
