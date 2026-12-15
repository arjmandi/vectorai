"""A menu of asymmetric verifier calls with optional retention of the first estimate."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .native import extension


@lru_cache(maxsize=24)
def actions(k, widths=4):
    if k not in (1, 2, 4, 8) or not 1 <= widths <= 4:
        raise ValueError("Invalid menu")
    t = [np.zeros(k, "i")]
    names = ["none"]
    for j in range(k):
        for w in range(1, widths + 1):
            v = np.zeros(k, "i")
            v[j] = w
            t.append(v)
            names.append(f"a{j}.{w}")
    for j, second in combinations(range(min(4, k)), 2):
        for w, u in product(range(1, widths + 1), repeat=2):
            v = np.zeros(k, "i")
            v[j] = w
            v[second] = u
            t.append(v)
            names.append(f"a{j}.{w}+a{second}.{u}")
    for depth in (4, 8):
        if depth > k:
            continue
        for w in range(1, widths + 1):
            v = np.zeros(k, "i")
            v[:depth] = w
            t.append(v)
            names.append(f"f{depth}.{w}")
    return np.stack(t), tuple(names)


@dataclass
class Menu:
    ranked: np.ndarray
    labels: tuple
    opening: np.ndarray
    plan: np.ndarray
    cost: np.ndarray
    prefix: np.ndarray
    index: np.ndarray

    @classmethod
    def from_order(cls, priority, fees):
        p = np.asarray(priority)
        f = np.asarray(fees)
        n, k = p.shape
        if (
            not n
            or f.ndim != 3
            or f.shape[:2] != (n, k)
            or (f <= 0).any()
            or f.dtype.kind not in "ui"
        ):
            raise ValueError("Check positive token charges")
        ranked, names = actions(k, f.shape[2])
        order = np.argsort(-p, axis=1, kind="stable")
        inv = np.argsort(order, axis=1)
        plan = ranked[:, inv].transpose(1, 0, 2).copy()
        cost = np.zeros((n, len(names)), "i")
        for i in range(k):
            c = np.column_stack([np.zeros(n, f.dtype), f[:, i]])
            cost += c[np.arange(n)[:, None], plan[:, :, i]]
        pre = []
        for t in ranked:
            s = np.count_nonzero(t)
            pre.append(not s or ((t[:s] == t[0]).all() and t[0] > 0))
        single = np.where(ranked, np.arange(k) * f.shape[2] + ranked, 0)
        return cls(ranked, names, order, plan, cost, np.array(pre), single)

    def estimate(self, law, weight, force=False):
        x, y = law.prices(weight, force)
        return extension("offer").evaluate(x, y, law.null, self.plan, force)

    def additive(self, values):
        # The first experiment is the free choice. Singles occupy the next k*w columns.
        gain = values - values[:, :1]
        z = values[:, :1].copy() + np.zeros_like(gain)
        for t in self.index.T:
            z += gain[:, t]
        return z

    def choose(self, law, which, bins, weight, force=False):
        n, k = self.opening.shape
        tasks = self.plan[np.arange(n), which]
        codes = np.full((n, k), -1, "i")
        i, j = np.nonzero(tasks)
        codes[i, j] = bins[i, j, tasks[i, j] - 1]
        return law.decide(tasks, codes, weight, force)


def realized(law, plan, bins, weight, force=False):
    """Report what each subexperiment would return. Never an input to prospective planning."""
    base, pay = law.prices(weight, force)
    n, m, k = plan.shape
    if bins.shape != pay.shape[:-1]:
        raise ValueError("Mismatched potential responses")
    index = bins[..., None]
    actual = np.take_along_axis(pay, index, axis=-1)[..., 0]
    upgrade = np.take_along_axis(law.revised >= law.original, index, axis=-1)[..., 0]
    if force:
        base = np.where(plan.any(2, keepdims=True), -np.inf, base[:, None, :])
    else:
        base = base[:, None, :]
    value = np.full((n, m), -np.inf)
    name = np.zeros((n, m), "i")
    buy = name.copy()
    row = np.arange(n)[:, None]
    for j in range(k):
        option = plan[:, :, j]
        width = np.maximum(0, option - 1)
        score = np.where(option == 0, base[:, :, j], actual[row, j, width])
        change = score > value
        take = upgrade[row, j, width] | force
        name = np.where(change, j, name)
        buy = np.where(change, np.where(take, option, 0), buy)
        value = np.maximum(value, score)
    return name, buy


def threshold(weights, atoms, base=0.0):
    """Exact linear pieces of the positive threshold integral in cumulative tail-mass units."""
    w = np.asarray(weights, "d")
    a = np.asarray(atoms, "d")
    if (
        w.ndim != 2
        or a.shape != w.shape
        or not w.size
        or not np.isfinite(w).all()
        or not np.isfinite(a).all()
        or min(w.min(), a.min(), base) < 0
        or not np.isfinite(base)
        or np.max(np.abs(w.sum(1) - 1)) > 1.0e-10
    ):
        raise ValueError("Invalid probabilities")
    heights = np.unique(np.r_[base, a[(a > base) & (w > 0)]])
    if len(heights) < 2:
        return np.zeros(1), np.empty(0)
    survival = (w[:, None, :] * (a[:, None, :] > heights[None, :-1, None])).sum(2)
    total = survival.sum(0)
    # Stable union probability even in the last, low-probability tail.
    union = np.zeros_like(total)
    for row in survival:
        union += row * (1.0 - union)
    slopes = union / total
    knots = np.r_[0.0, np.cumsum(np.diff(heights) * total)]
    return knots, slopes


def bounds(knots, slopes, steps):
    if steps < 1 or type(steps) is not int:
        raise ValueError("Expected a positive grid size")
    if not len(slopes):
        return 0.0, 0.0
    if len(knots) != len(slopes) + 1 or np.any(np.diff(slopes) < -1.0e-8):
        raise ValueError("Expected monotone response")
    s = knots[-1] / steps
    positions = np.searchsorted(knots[1:-1], s * np.arange(1, steps), side="right")
    total = slopes[positions].sum()
    return s * (total + slopes[0]), s * (total + slopes[-1])
