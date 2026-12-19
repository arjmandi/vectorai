"""Separate feasible shared shelves, fixed mixtures and privileged allocation bounds."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix

from .breadth import METHODS as FIXED
from .extent import BASE, BUDGET, LAST, METHODS
from .shelves_grade import resamples, titles
from .vertex_score import indices

FIELDS = ("complete", "fraction", "four", "coverage", "one", "single", "utility")
PRICES = (32, 128, 256)
ROUND = 10**9
RATE = 10**6


def metric(rank, depth):
    h = (rank > 0).sum(1)
    if np.min(h) < 1:
        raise ValueError("Check number of references")
    c = rank.max(1)[:, None] <= depth
    f = sum((x[:, None] > 0) & (x[:, None] <= depth) for x in rank.T) / h[:, None]
    return np.stack((c, f), axis=-1)


def grade(rank, width, book, masks):
    a = metric(rank, width)
    panels = []
    counts = []
    for group in ("primary", "four", "one"):
        idx, sizes = indices(book, masks[group])
        panels.append(titles(a[idx], sizes))
        counts.append(a[idx, :, 0].sum(0).astype(int))
    v = np.concatenate(panels, axis=2)
    u = (v[:, :, :4] @ np.array([1.0, 0.5, 1.0, 0.5])) / 2
    return np.concatenate([v, u[:, :, None]], axis=-1), np.stack(counts, axis=1)


def envelope(z):
    """Upper bound for all mixtures of fixed lengths, separately for every criterion."""
    if z.ndim != 1 or not np.isfinite(z).all() or len(z) < 2:
        raise ValueError("Bad grade curve")
    stack = []
    for k, y in enumerate(z):
        while len(stack) > 1:
            i, j = stack[-2:]
            if (z[j] - z[i]) * (k - j) > (y - z[j]) * (j - i):
                break
            stack.pop()
        stack.append(k)
    x = np.arange(len(z))
    v = np.interp(x, stack, z[stack])
    if (v < z - 1e-12).any() or np.max(np.diff(v, 2), initial=0) > 1e-12:
        raise ArithmeticError("Envelope check")
    return v


def static(curves):
    # All prefixes are allowed here, even shorter than the common first eight.
    single = np.maximum.reduce([curves[k].mean(0) for k in FIXED])
    each = np.maximum.reduce([curves[k] for k in FIXED])
    a = np.apply_along_axis(envelope, 0, single)
    b = np.apply_along_axis(envelope, 1, each)
    if np.min(b.mean(0) - a) < -1e-11:
        raise ArithmeticError("Work-specific policy should dominate")
    return a[BASE - 1 :], b[:, BASE - 1 :]


def comparisons(used, reps=20000):
    names = ["incoming", *[k for k in METHODS if k != "field"], "by_book", "paid512"]
    work = used["field"]
    n = len(work)
    if len(used["by_book"]) != n:
        raise ArithmeticError("Unpaired works")
    tags, cols = [], []
    for budget in PRICES:
        x = work[:, budget - BASE]
        for k in names:
            y = used["paid"][:, -1] if k == "paid512" else used[k][:, budget - BASE]
            for j in [6, 0, 1, 2, 3] if k == "paid512" else [6]:
                tags.append((budget, k, FIELDS[j]))
                cols.append(x[:, j] - y[:, j])
    z = np.column_stack(cols)
    mean = z.mean(0)
    p = resamples(np.random.default_rng(87693), "title", [1] * n, reps)
    w = p @ z
    low, high = np.quantile(w, (0.025, 0.975), axis=0)
    err = np.quantile(np.max(abs(w - mean), axis=1), 0.95)
    return [
        dict(
            depth=d,
            against=k,
            term=term,
            works=n,
            draws=reps,
            columns=len(tags),
            change=mean[j],
            low95=low[j],
            high95=high[j],
            radius=err,
            low=mean[j] - err,
            high=mean[j] + err,
        )
        for j, (d, k, term) in enumerate(tags)
    ]


@dataclass
class Choices:
    category: str
    groups: np.ndarray
    charge: np.ndarray
    gain: np.ndarray

    def validate(self):
        if (
            self.groups.ndim != 1
            or not len(self.groups)
            or self.groups.dtype.kind != "i"
            or self.charge.shape != self.groups.shape
            or self.gain.shape != (len(self.groups), 4)
            or not np.isfinite(self.charge).all()
            or not np.isfinite(self.gain).all()
            or np.min(self.charge) < 0
            or np.min(self.gain) < 0
            or np.max(self.gain) > 1 + 1e-12
            or not np.array_equal(np.unique(self.groups), np.arange(self.groups[-1] + 1))
            or np.any(np.diff(self.groups) < 0)
        ):
            raise ValueError("Check opportunity sets")

    def starts(self):
        return np.r_[0, np.flatnonzero(np.diff(self.groups)) + 1]

    def certificate(self, price, target):
        """Round to integer prices, lowering costs / requirements and raising benefits."""
        # We retain 11 decimal places of safety around each normalized input.
        p = np.rint(price * RATE).astype(object)
        p = np.array([int(t) for t in p], dtype=object)
        if np.any(p < 0):
            raise ArithmeticError("Bad dual sign")
        fee = np.floor((self.charge - 1e-11) * ROUND).astype(np.int64).astype(object) * RATE
        reward = np.ceil((self.gain + 1e-11) * ROUND).astype(np.int64).astype(object) @ p
        needed = np.floor((target - 1e-11) * ROUND).astype(np.int64).astype(object)
        bound = int(needed @ p + np.minimum.reduceat(fee - reward, self.starts()).sum())
        return bound, bound / (RATE * ROUND)

    def minimize(self, target, tolerance):
        self.validate()
        target = np.asarray(target, dtype=float) - tolerance
        if target.shape != (4,) or not np.isfinite(target).all() or tolerance < 0:
            raise ValueError("Bad floor")
        groups = int(self.groups[-1] + 1)
        n = len(self.charge)
        rows = csc_matrix((np.ones(n), (self.groups, np.arange(n))), shape=(groups, n))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning
            )
            r = linprog(
                self.charge,
                -self.gain.T,
                -target,
                rows,
                np.ones(groups),
                method="highs",
                options=dict(
                    threads=1, primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9
                ),
            )
        if not r.success:
            raise ArithmeticError(r.message)
        y = r.x @ self.gain
        valid = np.minimum(y - target, 0)
        if valid.min() < -1e-7 or r.x.min() < -1e-8 or np.max(abs(rows @ r.x - 1)) > 1e-7:
            raise ArithmeticError("Infeasible candidate")
        p = np.maximum(0, -r.ineqlin.marginals)
        base = np.minimum.reduceat(self.charge - self.gain @ p, self.starts()).sum()
        num, lower = self.certificate(p, target)
        if abs(r.fun - (p @ target + base)) > 1e-6 or not -1e-8 <= r.fun - lower < 0.001:
            raise ArithmeticError("Dual budget price did not certify")
        row = dict(
            category=self.category,
            tolerance=tolerance,
            groups=groups,
            options=n,
            used=int(np.sum(r.x > 1e-9)),
            mean=r.fun,
            lower=lower,
            integer=num,
            denominator=RATE * ROUND,
            slack=r.fun - lower,
        )
        for label, col in (("price", p), ("attained", y), ("target", target)):
            row.update({f"{label}_{k}": v for k, v in zip(FIELDS[:4], col, strict=True)})
        return row, r.x


def fixed_choices(curves, book, masks):
    a = np.stack([curves[k][:, BASE - 1 :, :4] for k in FIXED], axis=1)
    n, m, d, _ = a.shape
    work = np.unique(book[masks["primary"]])
    if len(work) != n or d != len(BUDGET):
        raise ValueError("Bad works")
    w = np.tile(BUDGET, m)
    yield Choices("common", np.zeros(len(w), int), w.astype(float), a.mean(0).reshape(-1, 4))
    rates = np.array([(book == b).sum() for b in work]) / len(book)
    # A book charged for every query but absent from the graded panel can stay at the floor.
    missing = np.sum(~np.isin(book, work))
    fee = np.r_[(rates[:, None] * w[None, :]).ravel(), BASE * missing / len(book)]
    yield Choices(
        "work",
        np.r_[np.repeat(np.arange(n), len(w)), n],
        fee,
        np.vstack((a.reshape(-1, 4) / n, np.zeros(4))),
    )


def ideal(rank, book, masks):
    """Only ranks of actual new gains can be cheapest at nonnegative prices."""
    n = len(rank)
    weights = []
    for k in ("primary", "four"):
        idx, sizes = indices(book, masks[k])
        a = np.zeros(n)
        a[idx] = np.repeat(1 / (len(sizes) * np.array(sizes)), sizes)
        weights.append(a)
    w = np.column_stack(weights)
    levels = np.sort(np.column_stack((np.full(n, BASE), np.clip(rank, BASE, LAST + 1))), axis=1)
    use = np.column_stack((np.ones(n, bool), np.diff(levels, axis=1) > 0)) & (levels <= LAST)
    m = metric(rank, levels)
    credit = (w[:, None, :, None] * m[:, :, None, :]).reshape(n, len(levels[0]), 4)
    return Choices("privileged", np.where(use)[0], levels[use] / n, credit[use])
