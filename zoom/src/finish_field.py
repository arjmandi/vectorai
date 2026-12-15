"""Optimize actual sentence ranges and track a bound for the sentence exposure objective."""

from dataclasses import dataclass

import numpy as np

from .native import extension


def coefficients(a):
    p = np.asarray(a, "d")
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or p.min() < 0:
        raise ValueError("Check paragraph weights")
    e = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    for u in p:
        e[1:] += u * e[:-1]
    return e[1:]


@dataclass(frozen=True)
class Field:
    w: np.ndarray
    linear: np.ndarray
    root: np.ndarray

    @classmethod
    def from_law(cls, distribution, row, active, fractional=0.5):
        """For a single component, keep the full-bank normalizer after restricting the menu."""
        m = np.asarray(active)
        n, k, total = distribution.w.shape
        if (
            not 0 <= row < n
            or k != 1
            or m.ndim != 1
            or len(m) < 1
            or m.dtype.kind not in "iu"
            or m.min() < 0
            or m.max() >= total
            or len(set(m)) != len(m)
            or not 0 <= fractional <= 10
        ):
            raise ValueError("Invalid subset of addresses")
        counts = distribution.counts[row]
        prob = np.diag(counts)[1:]
        # complete[h] already contains Pr(h present and required) / e_h(all).
        normal = distribution.complete[row, 0]
        zeros = prob == 0
        if np.any(normal[zeros] != 0):
            raise ArithmeticError("Inconsistent source mass")
        power = 1 / np.arange(1, 5)
        root = prob ** (1 - power) * normal**power
        return cls(distribution.w[row, 0, m], fractional * distribution.share[row, m], root)

    def gradient(self, x):
        return extension("finish_field").tangent(self.w, self.linear, self.root, np.asarray(x, "d"))

    def value(self, x):
        v = np.asarray(x, "d")
        if v.shape != self.w.shape or v.min() < 0 or v.max() > 1 + 1e-12:
            raise ValueError("Invalid exposure")
        e = coefficients(v * self.w)
        return self.linear @ v + self.root @ (e ** (1 / np.arange(1, 5)))

    def direct(self):
        return Field(self.w, self.linear, np.zeros(4))


@dataclass(frozen=True)
class Menu:
    left: np.ndarray
    right: np.ndarray
    fee: np.ndarray
    cover: np.ndarray
    size: int

    def flags(self, item):
        z = np.zeros(self.size, bool)
        z[self.left[item] : self.right[item]] = True
        return z


def windows(lengths, probabilities, whole=0.15, previous=None, budget=4096):
    """Undominated windows for a nonnegative paragraph price. Preserve an earlier choice."""
    n = len(lengths)
    w = np.asarray(lengths)
    theta = np.asarray(probabilities, "d")
    if (
        w.ndim != 1
        or w.dtype.kind not in "iu"
        or not 0 < n <= 4096
        or w.min() < 1
        or w.max() > 10**6
        or theta.shape != (n,)
        or not np.all(np.isfinite(theta))
        or theta.min() < 0
        or abs(theta.sum() - 1.0) > 1e-7
        or not 0 <= whole <= 1
        or not 0 <= budget <= 4096
    ):
        raise ValueError("Check window mass")
    old = np.zeros(n, bool) if previous is None else np.asarray(previous)
    if old.shape != (n,) or old.dtype != bool:
        raise ValueError("Invalid earlier view")
    need = np.flatnonzero(old)
    a = int(need[0]) if need.size else n - 1
    b = int(need[-1]) + 1 if need.size else 1
    start = np.concatenate(([0], w.cumsum(dtype="i8")))
    mass = np.concatenate(([0.0], (theta / theta.sum()).cumsum()))
    items = [] if need.size else [(0, 0.0, 0, 0)]
    for i in range(a + 1):
        for j in range(max(b, i + 1), n + 1):
            fee = int(start[j] - start[i])
            if fee > budget:
                break
            p = 1.0 if i == 0 and j == n else (1.0 - whole) * max(0.0, min(1.0, mass[j] - mass[i]))
            items.append((fee, -p, i, j))
    chosen = []
    peak = -1.0
    for cost, y, left, right in sorted(items):
        if -y > peak:
            chosen.append((left, right, cost, -y))
            peak = -y
    if not chosen:
        raise ValueError("Earlier words exceed budget")
    row = list(zip(*chosen, strict=True))
    return Menu(*(np.array(t, dtype="i" if j < 3 else "d") for j, t in enumerate(row)), n)


@dataclass
class Trace:
    prices: tuple
    selected: np.ndarray
    proposals: np.ndarray
    stats: np.ndarray

    def exposure(self, iteration=-1):
        return np.array(
            [m.cover[j] for m, j in zip(self.prices, self.selected[iteration], strict=True)]
        )

    def reading(self, iteration=-1):
        return [v.flags(j) for v, j in zip(self.prices, self.selected[iteration], strict=True)]


class Catalog:
    def __init__(self, menus):
        if not len(menus):
            raise ValueError("Empty catalog")
        self.menus = tuple(menus)
        self.offset = np.cumsum([0, *[len(x.fee) for x in self.menus]], dtype="i")
        self.cost = np.concatenate([x.fee for x in self.menus])
        self.mass = np.concatenate([x.cover for x in self.menus])

    def optimize(self, field, budget, steps=16, tolerance=0.0):
        if (
            not isinstance(budget, (int, np.integer))
            or not isinstance(steps, (int, np.integer))
            or len(field.w) != len(self.menus)
        ):
            raise ValueError("Check catalog dimensions")
        a, b, v = extension("finish_field").trace(
            field.w,
            field.linear,
            field.root,
            self.offset,
            self.cost,
            self.mass,
            budget,
            steps,
            tolerance,
        )
        if (
            not np.isfinite(v).all()
            or np.any(v[:, 4] > budget)
            or np.any(np.diff(v[:, 1]) < -1e-12)
            or np.any(np.diff(v[:, 2]) > 1e-12)
        ):
            raise ArithmeticError("Cost or running certificate changed")
        return Trace(self.menus, a, b, v)
