"""Utility of unordered evidence, distinct-source ceilings and exact title allocations."""

from dataclasses import dataclass

import numpy as np

from .native import extension

SCALE = 2**42
STYLES = ("sum", "step", "count")


def check(p):
    p = np.asarray(p, "d")
    if (
        p.ndim != 2
        or not p.size
        or not np.isfinite(p).all()
        or p.min() < 0
        or np.max(abs(p.sum(1) - 1)) > 1.0e-10
    ):
        raise ValueError("Check probability rows")
    return p


def envelope(prior, blend):
    """Simultaneously sharp for every prefix in the limit of separated local weights."""
    c = check(prior)
    if not 0 <= blend <= 1:
        raise ValueError("Check objective")
    r = np.arange(1, c.shape[1] + 1)
    k = np.arange(c.shape[1] + 1)[:, None]
    return np.minimum(1, c @ (blend * (k >= r) + (1 - blend) * np.minimum(1, k / r)).T)


def poly(w, d):
    # e(0)=1 and e(j; first i)=sum_t<=i w[t]*e(j-1;first t-1).
    n, m = w.shape
    z = [np.ones((n, m + 1))]
    for _ in range(d):
        y = np.zeros((n, m + 1))
        np.cumsum(w * z[-1][:, :-1], axis=1, out=y[:, 1:])
        z.append(y)
    return z


def rewards(logit, prior, alpha=1.0, width=None):
    """Sorted logits. Return complete and fractional recovery at prefixes including zero."""
    x = np.asarray(logit, "d")
    c = check(prior)
    if (
        x.ndim != 2
        or len(x) != len(c)
        or x.shape[1] < c.shape[1]
        or not np.isfinite(x).all()
        or not 0 < alpha <= 100
        or np.any(x[:, 1:] > x[:, :-1])
    ):
        raise ValueError("Check logits, order, scale and dimensions")
    n, m = x.shape
    d = c.shape[1]
    k = m if width is None else width
    if type(k) is not int or k < 1 or k > m or d > 12:
        raise ValueError("Check returned prefix or set size")
    w = np.exp(np.maximum(-40.0, (x - x[:, :1]) * alpha))
    f = poly(w, d)
    g = poly(w[:, ::-1], d - 1)
    whole = np.zeros((n, k + 1))
    fraction = np.zeros_like(whole)
    for r in range(1, d + 1):
        # Split the subset between an i-item prefix and its complement.
        z = c[:, r - 1 : r] / f[r][:, -1:]
        hit = f[r][:, : k + 1] * z
        whole += hit
        fraction += hit
        for a in range(1, r):
            fraction += (a / r) * z * f[a][:, : k + 1] * g[r - a][:, ::-1][:, : k + 1]
    if (
        not np.isfinite(whole + fraction).all()
        or (fraction > 1 + 1e-10).any()
        or (whole > fraction + 1.0e-10).any()
    ):
        raise ArithmeticError("Unstable subset law")
    return np.maximum.accumulate(whole, axis=1), np.maximum.accumulate(fraction, axis=1)


@dataclass
class Allocation:
    counts: np.ndarray
    gain: np.ndarray
    ceiling: np.ndarray

    @property
    def gap(self):
        return self.ceiling - self.gain

    def stop(self, tol=0.0):
        if not 0 <= tol <= 1:
            raise ValueError("Check tolerance")
        return (self.gap <= int(SCALE * tol)).all(1)


def allocate(title, prior, whole, share, blend, levels, rule="count"):
    """Open titles form the first columns. Unknown titles get a utility envelope."""
    title = check(title)
    prior = check(prior)
    n, b = title.shape
    c = np.asarray(whole, "d")
    f = np.asarray(share, "d")
    caps = np.asarray(levels)
    if (
        c.ndim != 3
        or c.shape[0] != n
        or not 1 <= c.shape[1] <= b
        or f.shape != c.shape
        or np.any(c[:, :, 0] != 0)
        or np.any(f[:, :, 0] != 0)
        or np.any(c[:, :, 1:] < c[:, :, :-1])
        or np.any(f[:, :, 1:] < f[:, :, :-1])
        or len(prior) != n
        or rule not in STYLES
        or caps.ndim != 1
        or caps.dtype.kind not in "iu"
        or not len(caps)
        or min(caps) < 1
        or max(caps) >= c.shape[2]
        or np.any(c > f + 1.0e-9)
        or not np.isfinite(c + f).all()
        or f.max() > 1.0 + 1.0e-9
        or c.min() < 0
    ):
        raise ValueError("Check utility grid")
    seen = c.shape[1]
    k = max(caps)
    upper = envelope(prior, blend)
    fore = upper[:, np.minimum(np.arange(k + 1), upper.shape[1] - 1)]
    y = np.minimum((c[:, :, : k + 1] * blend + f[:, :, : k + 1] * (1.0 - blend)), fore[:, None, :])
    a = np.floor(SCALE * title[:, :seen, None] * y).astype("i8")
    z = np.floor(SCALE * title[:, seen:, None] * upper[:, None, :]).astype("i8")
    plan, u, v = extension("library_dp").solve(a, z, caps.astype("i"), STYLES.index(rule))
    if (v < u).any() or np.any(plan.sum(2) != caps):
        raise ArithmeticError("Invalid allocation")
    return Allocation(plan, u, v)
