"""Integer bounds on an actual finite update, independent of the optimizer's stopping test."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .native import extension

Q = 1 << 23
STAGES = (1, 4, 16, 64, 256, 1024)


def grid(x):
    v = np.asarray(x, float)
    check(
        v.ndim == 1
        and 1 <= len(v) <= 8192
        and np.isfinite(v).all()
        and (v >= 0).all()
        and (v <= 1).all()
    )
    return np.rint(v * Q).astype("i8")


def weights(x):
    check(x.ndim == 1 and np.isfinite(x).all() and x.min() >= 0 and abs(x.sum() - 1) < 1e-8)
    a = x * (Q / x.sum())
    r = a.astype("i8")
    n = Q - int(r.sum())
    check(0 <= n <= len(a))
    if n:
        order = np.argsort(-(a - r), kind="stable")
        r[order[:n]] += 1
    check(r.min() >= 0 and r.sum() == Q)
    return r


def square(x):
    return int(np.dot(x, x))


def certificate(p, u, h):
    check(
        p.shape == u.shape == (h.shape[1],)
        and len(p) <= 8192
        and h.dtype == p.dtype == u.dtype == np.dtype("i8")
    )
    check(0 <= p.min() <= p.max() <= Q and 0 <= u.min() <= u.max() <= Q)
    return square(p) - square(u) - 2 * Q * int((h @ (p - u)).max())


def bound(p, x, w, h):
    check(
        w.dtype == h.dtype == np.dtype("i8")
        and w.shape == (len(h),)
        and w.min() >= 0
        and w.sum() == Q
    )
    check(np.array_equal(w @ h, x))
    return square(p - x)


def safe_step(p, x, h):
    d = p - x
    norm = square(d)
    if not norm:
        return p.copy()
    alpha = min(1.0, max(0.0, (int(p @ d) - Q * int((h @ d).max())) / norm))
    return np.rint(p - alpha * d).astype("i8")


@dataclass(frozen=True)
class Result:
    limit: int
    count: int
    transfers: int
    columns: int
    values: np.ndarray
    lower: int
    upper: int
    mixture: np.ndarray
    upper_weights: np.ndarray
    raw: np.ndarray
    raw_gain: int
    raw_upper: int
    chosen: str

    def audit(self, p, h):
        check(0 <= self.transfers <= self.count <= self.limit and self.columns <= len(h))
        check(self.lower == certificate(p, self.values, h) and 0 <= self.lower <= self.upper)
        check(self.upper == bound(p, self.mixture, self.upper_weights, h))
        check(square(self.values - self.mixture) <= self.upper - self.lower)
        check(
            self.raw_gain == certificate(p, self.raw, h) and self.raw_upper == square(p - self.raw)
        )
        check(self.lower >= self.raw_gain and self.upper <= self.raw_upper)

    def stable(self, lead, path=False):
        return bool(lead > 0 and int(lead) ** 2 > (18 if path else 2) * (self.upper - self.lower))


def solve(p, inventory, stages=STAGES, verify=True):
    check(len(p) == inventory.n and p.dtype == np.dtype("i8") and (p >= 0).all() and (p <= Q).all())
    h = inventory.flags().astype("i8")
    check(h.shape == (len(inventory.bits), len(p)) and not h[0].any())
    coefficients, fees = extension("acacia_flow").solve(inventory.bits, p / Q, list(stages))
    best = p.copy()
    lower = 0
    upper = square(p)
    mixture = np.zeros_like(p)
    upper_weights = np.zeros(len(h), "i8")
    upper_weights[0] = Q
    chosen = "unchanged"
    trail = []
    for limit, y, work in zip(stages, coefficients, fees, strict=True):
        w = weights(y)
        raw = w @ h
        ceiling = square(p - raw)
        if ceiling < upper:
            upper = ceiling
            upper_weights = w
            mixture = raw
        full = certificate(p, raw, h)
        u = safe_step(p, raw, h)
        partial = certificate(p, u, h)
        for tag, v, d in (("full", raw, full), ("partial", u, partial)):
            if d > lower:
                chosen = f"{tag}_{limit}"
                best = v
                lower = d
        check(lower <= upper and square(best - mixture) <= upper - lower)
        r = Result(
            limit,
            *map(int, work),
            best,
            lower,
            upper,
            mixture,
            upper_weights,
            raw,
            full,
            ceiling,
            chosen,
        )
        if verify:
            r.audit(p, h)
        trail.append(r)
    return trail


def implication(p, inventory, passes=8):
    check(p.shape == (inventory.n,) and p.dtype == np.dtype("i8"))
    u = extension("acacia_flow").order(inventory.bits, p, passes)
    d = certificate(p, u, inventory.flags().astype("i8"))
    check(d >= 0)
    return u, d
