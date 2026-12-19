"""Paired whole-title reweighting, static mixtures and tie-aware event discrimination."""

import numpy as np

from .frontier import upper


class Titles:
    def __init__(self, names, n=20000, seed=571409):
        a = np.asarray(names)
        if a.ndim != 1 or not a.size or type(n) is not int or n < 1:
            raise ValueError("Check book groups")
        self.labels, self.group, self.count = np.unique(a, return_inverse=True, return_counts=True)
        self.k = len(self.labels)
        rng = np.random.default_rng(seed)
        self.draws = np.vstack(
            (
                np.ones(self.k, dtype="i8"),
                rng.multinomial(self.k, np.full(self.k, 1.0 / self.k), size=n),
            )
        )
        self.mass = self.draws @ self.count
        self.n = n

    def means(self, values):
        a = np.asarray(values, "d")
        if (
            a.ndim not in (1, 2)
            or not a.size
            or len(a) != len(self.group)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected finite scores for each question")
        sums = np.zeros((self.k, *a.shape[1:]))
        np.add.at(sums, self.group, a)
        raw = self.draws @ sums
        return raw / (self.mass[:, None] if a.ndim == 2 else self.mass)

    def auc(self, forecast, event):
        """For each draw, ask if a randomly selected positive outranks a negative."""
        x = np.asarray(forecast, "d")
        y = np.asarray(event)
        if (
            x.ndim != 1
            or x.shape != y.shape
            or y.dtype != bool
            or len(x) != len(self.group)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Each question needs a score and a binary event")
        yes = np.bincount(self.group[y], minlength=self.k)
        no = self.count - yes
        values = np.zeros((self.k, self.k))
        for j in range(self.k):
            items = np.sort(x[(self.group == j) & (~y)])
            lo = np.searchsorted(items, x[y], side="left")
            hi = np.searchsorted(items, x[y], side="right")
            values[:, j] = np.bincount(self.group[y], (hi + lo) / 2.0, minlength=self.k)
        win = ((self.draws @ values) * self.draws).sum(1)
        total = (self.draws @ yes) * (self.draws @ no)
        return np.divide(win, total, out=np.full(self.n + 1, np.nan), where=total > 0)


def interval(vector, adjust=1):
    """First row is the unresampled sample. Omit inference for missing budgets."""
    x = np.asarray(vector, "d")
    if x.ndim != 1 or len(x) < 2 or not (isinstance(adjust, int) and adjust >= 1):
        raise ValueError("Check sample and number of comparisons")
    good = np.isfinite(x[1:])
    n = int(good.sum())
    if not good.all() or not np.isfinite(x[0]):
        lo = hi = left = right = np.nan
    else:
        lo, hi, left, right = np.quantile(x[1:], [0.025, 0.975, 0.025 / adjust, 1 - 0.025 / adjust])
    return dict(
        estimate=x[0],
        draws=len(good),
        feasible=n,
        low=lo,
        high=hi,
        adjusted_low=left,
        adjusted_high=right,
    )


def mix(fees, values, cap):
    """One budget per resample. Below all fixed costs, a lottery is impossible."""
    x, y, a = np.asarray(fees, "d"), np.asarray(values, "d"), np.asarray(cap, "d")
    if (
        x.ndim != 2
        or not x.size
        or x.shape != y.shape
        or a.shape != (len(x),)
        or not np.isfinite(a).all()
        or a.min() < 0
    ):
        raise ValueError("Check static alternatives and budgets")
    t = x.min(1)
    ok = a >= t
    reply = upper(x, y, np.maximum(t, a)[:, None])
    result = np.where(ok, reply.value[:, 0], np.nan)
    if not ok[0]:
        return result, (-1, -1, np.nan)
    return result, (int(reply.left[0, 0]), int(reply.right[0, 0]), float(reply.weight[0, 0]))


def within(fixed, price, required):
    """Least cost among single operating points meeting every quality floor."""
    q = np.asarray(fixed, "d")
    c = np.asarray(price, "d")
    floor = np.asarray(required, "d")
    if (
        q.ndim != 2
        or not q.size
        or c.shape != (len(q),)
        or floor.shape != (q.shape[1],)
        or c.min() < 0
        or any(not np.isfinite(a).all() for a in (q, c, floor))
    ):
        raise ValueError("Check operating points and thresholds")
    ix = np.flatnonzero((q >= floor).all(1))
    return int(ix[np.argmin(c[ix])]) if len(ix) else None
