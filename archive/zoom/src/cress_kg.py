"""A Gaussian model of observable score changes across alternative excerpts."""

import math

import numpy as np

from .guten import check
from .native import extension

KERNELS = ("independent", "power", "linear", "positions", "vocabulary", "interval")
DIRECT = KERNELS[0]
PRIMARY = KERNELS[1]
FLOOR = 0.15


def program(edges):
    return extension("cress").Graph(*edges)


def correlation(kind, kernels, groups):
    """Average duplicate observations before normalizing the covariance."""
    check(kind in KERNELS and groups.ndim == 1 and groups.dtype.kind in "iu")
    n = int(groups.max()) + 1
    counts = np.bincount(groups, minlength=n)
    check(np.all(counts > 0))
    eye = np.eye(n)
    if kind == DIRECT:
        return eye
    x = np.asarray(kernels, dtype="d")
    check(x.shape == (3, len(groups), len(groups)) and np.isfinite(x).all())
    if kind == "power":
        g = np.square(np.square(x)).mean(0)
    elif kind == "linear":
        g = x.mean(0)
    else:
        g = x[KERNELS.index(kind) - 3]
    if n == len(groups):
        k = g[np.ix_(np.argsort(groups), np.argsort(groups))]
    else:
        avg = (groups == np.arange(n)[:, None]) / counts[:, None]
        k = avg @ g @ avg.T
    z = np.sqrt(np.maximum(0, np.diag(k)))
    den = z[:, None] * z[None, :]
    cov = np.divide(k, den, out=np.zeros_like(k), where=den > 0)
    np.fill_diagonal(cov, 1)
    return (1 - FLOOR) * (0.5 * (cov + cov.T)) + FLOOR * eye


def update(mean, cov, index, y, precision=np.inf):
    """Integrate a single precision increment in place."""
    v = cov[index, index]
    check(v > 0 and precision > 0 and np.isfinite(y))
    w = cov[:, index].copy()
    den = v + 1 / precision
    mean += w * ((y - mean[index]) / den)
    cov -= np.outer(w, w) / den
    if np.isposinf(precision):
        mean[index] = y
        cov[:, index] = 0
        cov[index, :] = 0


def closed(cov, observed, y):
    idx = np.flatnonzero(observed)
    if len(idx) == 0:
        return np.zeros(len(cov)), cov.copy()
    p = cov[idx]
    v = np.linalg.solve(p[:, idx], p)
    mu = y[idx] @ v
    k = cov - p.T @ v
    mu[idx] = y[idx]
    k[:, idx] = 0
    k[idx] = 0
    return mu, 0.5 * (k + k.T)


def enumerate_paths(edges):
    a, b = edges
    n, m = a.shape
    # Earliest last, then middle, then first.
    return np.array(
        [
            (i, j + n, k + m + n)
            for k in range(b.shape[1])
            for j in np.flatnonzero(b[:, k])
            for i in np.flatnonzero(a[:, j])
        ],
        dtype="i",
    ).reshape(-1, 3)


def value_slow(a, b):
    """Enumerated, sorted hull with independent CDF integration."""

    def cdf(x):
        return 0.5 * math.erfc(-x / math.sqrt(2))

    def density(x):
        return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

    lines = sorted(zip(b.tolist(), a.tolist(), strict=True))
    hull = []
    for slope, intercept in lines:
        if hull and hull[-1][0] == slope:
            hull.pop()
        x = -math.inf
        while hull:
            v, h, z = hull[-1]
            x = (h - intercept) / (slope - v)
            if x > z:
                break
            hull.pop()
        hull.append((slope, intercept, x if hull else -math.inf))
    baseline = max(a)
    total = []
    for i, (v, h, t) in enumerate(hull):
        end = hull[i + 1][2] if i + 1 < len(hull) else math.inf
        total.append((h - baseline) * (cdf(end) - cdf(t)) + v * (density(t) - density(end)))
    return math.fsum(total)


class Gaussian:
    """An acquisition layer with no access to the data store."""

    def __init__(self, prior, cov, groups, mode="rank"):
        check(mode in ("rank", "closed"))
        self.mode = mode
        self.prior = np.array(prior, dtype="d", copy=True)
        self.groups = np.asarray(groups)
        self.original = cov
        self.cov = cov.copy()
        self.mean = np.zeros(len(cov))
        self.observed = np.zeros(len(cov), bool)
        self.y = np.full(len(cov), np.nan)
        self.measured = np.full(len(prior), np.nan)
        check(cov.shape == (len(self.mean),) * 2 and np.all(np.diag(cov) > 0))
        check(self.groups.shape == self.prior.shape and len(prior) > 0 and np.isfinite(prior).all())
        check(np.array_equal(np.unique(self.groups), np.arange(len(cov))))

    def reveal(self, i, actual):
        check(0 <= i < len(self.observed) and not self.observed[i])
        part = self.groups == i
        values = np.asarray(actual)
        check(values.shape == self.prior[part].shape and np.isfinite(values).all())
        self.measured[part] = values
        shock = values - self.prior[part]
        self.y[i] = shock.mean()
        self.observed[i] = True
        if self.mode == "rank":
            update(self.mean, self.cov, i, self.y[i])
        else:
            self.mean, self.cov = closed(self.original, self.observed, self.y)
        return float(np.max(np.abs(shock - self.y[i])))

    def estimate(self):
        return np.where(
            self.observed[self.groups], self.measured, self.prior + self.mean[self.groups]
        )

    def slopes(self, indices):
        d = np.diag(self.cov)[indices]
        check((d > 0).all())
        return self.cov[indices][:, self.groups] / np.sqrt(d)[:, None]

    def value(self, graph):
        indices = np.flatnonzero(~self.observed)
        slopes = self.slopes(indices)
        gains, costs = graph.gains(self.estimate(), slopes)
        k = np.full(len(self.mean), -np.inf)
        k[indices] = gains
        return k, int(costs.sum())
