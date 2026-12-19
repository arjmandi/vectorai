"""Threshold training, discrete optimization and optional continuous-time resolution studies."""

from dataclasses import dataclass

import numpy as np

from .sentry_coin import OPTIONS, Schedule, certify


@dataclass(frozen=True)
class Rules:
    n: int
    cut: np.ndarray
    wrong: np.ndarray
    saved: np.ndarray

    def __post_init__(self):
        m = len(self.cut)
        if (
            self.n < 1
            or m < 1
            or self.cut.shape != (m,)
            or self.wrong.shape != (m,)
            or self.saved.shape != (m,)
            or self.saved.dtype.kind != "i"
            or self.wrong.dtype.kind != "i"
            or self.wrong.min() < 0
            or self.wrong.max() > self.n
            or self.saved.min() < 0
            or np.any(np.isnan(self.cut))
            or np.any(self.cut == -np.inf)
        ):
            raise ValueError("Check opportunity curve")

    def tradeoff(self):
        # A fixed threshold may be strictly below the upper *convex* boundary.
        # Discard only deterministic choices dominated on both axes.
        order = np.lexsort((-self.cut, -self.saved, self.wrong))
        prev = np.maximum.accumulate(self.saved[order])
        keep = np.r_[True, prev[1:] > prev[:-1]]
        idx = order[keep]
        return Rules(self.n, self.cut[idx], self.wrong[idx], self.saved[idx])

    def upper(self, both=False):
        """Keep upper hull vertices in increasing order of error counts."""
        if both:
            # A coarse block can temporarily reverse the order of stage values.
            order = np.lexsort((-self.cut, -self.saved, self.wrong))
            idx = order[np.r_[True, np.diff(self.wrong[order]) > 0]]
            r = Rules(self.n, self.cut[idx], self.wrong[idx], self.saved[idx])
        else:
            r = self.tradeoff()
        ids = []
        x = list(map(int, r.wrong))
        y = list(map(int, r.saved))
        for i in range(len(x)):
            while len(ids) >= 2:
                a, b = ids[-2:]
                if (y[b] - y[a]) * (x[i] - x[b]) > (y[i] - y[b]) * (x[b] - x[a]):
                    break
                ids.pop()
            ids.append(i)
        return Rules(r.n, r.cut[ids], r.wrong[ids], r.saved[ids])

    @property
    def slopes(self):
        x, y = np.diff(self.wrong), np.diff(self.saved)
        if np.any(x <= 0):
            raise ValueError("Use the upper envelope")
        return y / x


def learn(score, bad, saved):
    """Sweep confidence thresholds in decreasing order, replacing only earlier proposals."""
    x, y, v = np.asarray(score, float), np.asarray(bad), np.asarray(saved)
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or y.shape != x.shape
        or v.shape != x.shape
        or not np.isfinite(x).all()
        or y.dtype != bool
        or v.dtype.kind != "i"
        or v.min() < 0
        or int(v.max()) * len(v) > np.iinfo(np.int64).max
    ):
        raise ValueError("Invalid training panel")
    n, d = x.shape
    best = np.maximum.accumulate(x, axis=1)
    records = np.column_stack([np.ones(n, bool), x[:, 1:] > best[:, :-1]])
    gain = np.zeros((n, d), "i8")
    errs = np.zeros_like(gain)
    prev_y = np.zeros(n, "i8")
    prev_v = prev_y.copy()
    for j in reversed(range(d)):
        keep = records[:, j]
        gain[keep, j] = v[keep, j] - prev_v[keep]
        errs[keep, j] = y[keep, j] - prev_y[keep]
        prev_v[keep] = v[keep, j]
        prev_y[keep] = y[keep, j]
    order = np.argsort(-x[records], kind="stable")
    values = x[records][order]
    last = np.r_[values[:-1] != values[1:], True]
    cuts = np.r_[np.inf, values[last]]
    delta = [np.r_[0, np.cumsum(a[records][order], dtype=np.int64)[last]] for a in (errs, gain)]
    return Rules(n, cuts, *delta)


@dataclass(frozen=True)
class Plan:
    law: Schedule
    cuts: np.ndarray
    value: float
    objective: float

    def __post_init__(self):
        if (
            self.cuts.ndim != 2
            or not len(self.cuts)
            or self.cuts.shape[1] != self.law.stages
            or np.isnan(self.cuts).any()
            or np.isneginf(self.cuts).any()
            or not np.isfinite((self.value, self.objective)).all()
        ):
            raise ValueError("Check planned estimates")


def operator(prob, wrong, saved):
    """Map the future value into the value with one extra request at this stage."""
    j = len(prob)
    a = np.eye(j + 1)
    stay = np.arange(j)
    a[stay, stay] -= prob * wrong
    a[stay, stay + 1] += prob * wrong
    # Always-full is the implicit zero boundary. The last coordinate stores affine shifts.
    a[:-1, -1] = (1 - prob) * saved
    return a


def stationary(data, law, n):
    """The same threshold for all times and stages. Search every undominated threshold."""
    if type(n) is not int or n < 1:
        raise ValueError("Invalid horizon")
    r = data.tradeoff()
    p = np.asarray(law.probs)
    if np.any(p[1:] < p[:-1]) or np.any(p <= 0) or np.any(p > 1):
        raise ValueError("Require nondecreasing probabilities")
    j = law.stages
    k = np.arange(j)
    a = np.broadcast_to(np.eye(j + 1), (len(r.cut), j + 1, j + 1)).copy()
    a[:, k, k] -= p * r.wrong[:, None] / r.n
    a[:, k, k + 1] += p * r.wrong[:, None] / r.n
    a[:, :-1, -1] = (1 - p) * r.saved[:, None] / r.n
    expected = np.linalg.matrix_power(a, n)[:, 0, -1]
    i = expected.argmax()
    return Plan(law, np.full((n, j), r.cut[i]), float(expected[i]), float(expected[i]))


def field(curve, law, n, *, parts=1, width=1):
    """Unit steps exactly solve the known-count problem. Finer steps solve a different model."""
    if any(type(x) is not int or x < 1 for x in (n, parts, width)) or min(parts, width) > 1:
        raise ValueError("Invalid time grid")
    r = curve.upper(both=width > 1)
    if r.wrong[0] != 0:
        raise ValueError("Need a no-error option")
    edge = -r.slopes
    p = np.asarray(law.probs)
    if np.any(p[1:] < p[:-1]) or np.any(p <= 0) or np.any(p > 1):
        raise ValueError("Require nondecreasing probabilities")
    price = np.divide(p, 1 - p, out=np.full(p.shape, np.inf), where=p < 1)
    j = len(p)
    net = (1 - p[:, None]) * r.saved[None, :] / r.n
    risk = p[:, None] * r.wrong[None, :] / r.n
    steps = np.empty((n, j), np.intp)
    v = np.zeros(j + 1)
    u = np.zeros(j + 1)
    k = np.arange(j)
    one = parts == 1
    finite = np.isfinite(price).all()
    for start in range(0, n, width):
        h = min(width, n - start)
        for t in range(parts):
            diff = v[:-1] - v[1:]
            if not finite:
                diff[p == 1] = 1.0
            idx = np.searchsorted(edge, -price * diff)
            if t == 0:
                steps[start : start + h] = idx
                if not one:
                    u[:-1] += net[k, idx] - risk[k, idx] * (u[:-1] - u[1:])
            if h == 1:
                v[:-1] += (net[k, idx] - risk[k, idx] * diff) / parts
            else:
                a = operator(p, r.wrong[idx] / r.n, r.saved[idx] / r.n)
                v[-1] = 1.0
                v = np.linalg.matrix_power(a, h) @ v
                v[-1] = 0.0
    return Plan(law, r.cut[steps[::-1]], float(v[0] if one else u[0]), float(v[0]))


def choose(data, n, allowed=None):
    """Fit the audit schedule and stopping rule without any future questions."""
    limit = n // 100 if allowed is None else allowed
    laws = [certify(j, b, limit) for j, b in OPTIONS]
    a = [field(data, k, n) for k in laws]
    b = [stationary(data, k, n) for k in laws]

    def pick(plans):
        return max(plans, key=lambda z: z.value)

    return (
        dict(
            dynamic=pick(a),
            fixed=pick(b),
            constant=pick([u for u in a if u.law.base == 1]),
            single=a[0],
        ),
        a,
        b,
    )
