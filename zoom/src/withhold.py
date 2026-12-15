"""Expected value of reviewing one paragraph in a display with a hard length limit."""

from dataclasses import dataclass

import numpy as np

from .native import extension

METHODS = ("exact", "fractional", "repeat", "slots")


def clean(x, c, m, k):
    p = np.asarray(x, "d")
    v = np.asarray(c)
    if (
        p.ndim != 2
        or p.shape != v.shape
        or not p.size
        or not np.isfinite(p).all()
        or p.min() <= 0
        or p.max() >= 1
    ):
        raise ValueError("Check prior probabilities")
    if (
        v.dtype.kind not in "iu"
        or v.min() < 1
        or v.max() > 10**8
        or not isinstance(m, int)
        or not 1 <= m <= p.shape[1]
        or not isinstance(k, int)
        or k < 1
        or k > 100000
    ):
        raise ValueError("Check lengths, budget or reviewable width")
    return p, v.astype("i", copy=False)


def profile(p, words, cap, m, goal, method="exact", slots=8):
    p, cost = clean(p, words, m, cap)
    if method not in METHODS or goal not in ("mass", "complete"):
        raise ValueError("Unknown gain request")
    if method == "slots":
        if not isinstance(slots, int) or slots < 1 or slots > p.shape[1]:
            raise ValueError("Check display width")
        cap = slots
        cost = np.ones_like(cost)
    u = p if goal == "mass" else -np.log1p(-p)
    q = extension("withhold").profile(cost, u, cap, m, METHODS.index(method) % 3)
    present = q[:, :, 1] >= 0
    d = np.maximum(0, q[:, :, 0] - q[:, :, 1])
    if goal == "mass":
        boundary = d
        factor = np.ones_like(d)
    else:
        boundary = -np.expm1(-d)
        omitted = u.sum(axis=1, keepdims=True) - u[:, :m] - q[:, :, 0]
        if omitted.min() < -1e-8:
            raise ArithmeticError("Impossible completion probability")
        factor = np.exp(-np.maximum(omitted, 0))
    return np.where(present, boundary, 1.0), np.where(present, factor, 0.0)


@dataclass
class Signal:
    null: np.ndarray
    positive: np.ndarray

    def __post_init__(self):
        a, b = self.null, self.positive
        if a.ndim != 3 or not a.size or b.shape != a.shape:
            raise ValueError("Check channel shapes")
        for x in (a, b):
            if (
                not np.isfinite(x).all()
                or x.min() <= 0
                or not np.allclose(x.sum(2), 1.0, rtol=0, atol=1.0e-9)
            ):
                raise ValueError("Need positive conditional signals")

    def expected(self, p):
        u = p[:, : self.null.shape[1]]
        if u.shape != self.null.shape[:2]:
            raise ValueError("Check signal and forecast widths")
        joint = self.positive * u[:, :, None]
        raw = joint + self.null * (1.0 - u[:, :, None])
        return raw, joint / raw

    def value(self, p, words, cap, goal, method="exact", slots=8):
        prior = np.asarray(p, dtype="d")
        m = self.null.shape[1]
        cut, factor = profile(prior, words, cap, m, goal, method, slots)
        raw, updated = self.expected(prior)
        # Expected positive change of action. Evaluate only the opposite
        # side of the threshold to avoid cancellation at extreme margins.
        diff = updated - cut[:, :, None]
        reverse = np.where((prior[:, :m] > cut)[:, :, None], -diff, diff)
        return factor * (raw * np.maximum(0.0, reverse)).sum(2)

    def revise(self, logits, obs, mask):
        if (
            obs.shape != mask.shape
            or mask.shape != self.null.shape[:2]
            or obs.dtype.kind not in "iu"
            or mask.dtype != bool
        ):
            raise ValueError("Check observation positions")
        i, j = np.nonzero(mask)
        z = obs[i, j]
        if len(z) and (z.min() < 0 or z.max() >= self.null.shape[2]):
            raise ValueError("Unexpected response")
        updated = logits.copy()
        updated[i, j] += np.log(self.positive[i, j, z]) - np.log(self.null[i, j, z])
        return updated


def allocate(utility, fees, budget, skip=None, fill=False):
    """Sort by value per token and take whole calls that fit. No optimality claim for batches."""
    v = np.asarray(utility, dtype="d")
    c = np.asarray(fees)
    if (
        v.ndim != 2
        or v.shape != c.shape
        or not v.size
        or not np.isfinite(v).all()
        or c.dtype.kind not in "iu"
        or c.min() <= 0
        or not isinstance(budget, (int, np.integer))
        or budget < 0
    ):
        raise ValueError("Check review price")
    active = np.ones(c.shape, bool) if skip is None else ~np.asarray(skip, dtype=bool)
    if active.shape != c.shape:
        raise ValueError("Check ignored reviews")
    if not fill:
        active &= v > 0
    flat = np.flatnonzero(active)
    order = flat[np.argsort(-(v / c).ravel()[flat], kind="stable")]
    out = np.zeros(c.size, bool)
    amount = int(budget)
    unit = c.ravel()
    for i in order:
        if unit[i] <= amount:
            out[i] = True
            amount -= int(unit[i])
            if not amount:
                break
    return out.reshape(c.shape)
