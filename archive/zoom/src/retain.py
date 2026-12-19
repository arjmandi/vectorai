"""Protect the chance of seeing some relevant evidence at the first display."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .claim_mask import integers
from .elastic import LIMITS, SCALE, compare, measure, priced, valid, weight
from .native import extension
from .show_evidence import add_best

FLOORS = (-1, 0, 1, 10, 25, 50, 75, 90, 100)
POWERS = (0, 25, 50, 100, 200, 400)
BONUS = (0, 5, 20, 50, 100, 200, 400)
OTHER = ("fixed", "reserve", "elastic", "half", "cheapest", "anchorlog")


@dataclass(frozen=True)
class Policy:
    power: int
    bonus: int
    floor: int

    @property
    def key(self):
        return f"p{self.power}_h{self.bonus}_f{self.floor}"

    def check(self):
        if self.power not in POWERS or self.bonus not in BONUS or self.floor not in FLOORS:
            raise ValueError("Check protection policy")


def choices():
    return {
        p.key: p
        for g in POWERS
        for h in (BONUS if g in (50, 100) else (0,))
        for f in FLOORS
        if g != 50 or not h or f > 0
        for p in (Policy(g, h, f),)
    }


@dataclass
class Assignment:
    widths: np.ndarray
    value: int
    lower: int
    upper: int
    price: int
    items: int
    kept: int
    states: int


def choose(table, minimum, cash, trim=True):
    v = np.asarray(table)
    if v.ndim != 2 or not v.size or v.dtype.kind not in "iu" or v.min() < 0 or v.max() > 2**40:
        raise ValueError("Expected a nonnegative integer table")
    bound = integers(minimum, 0, v.shape[1] - 1, v.shape[0])
    result = Assignment(*extension("menus").choose(v, bound, index(cash), trim))
    grant = result.widths
    if (
        grant.sum() > cash
        or (grant < bound).any()
        or result.value != v[np.arange(len(v)), grant].sum()
        or result.lower > result.value
        or result.value > result.upper
    ):
        raise ArithmeticError("Incorrect quote choices")
    return result


def success(x):
    return -np.expm1(-x)


def transformed(logged, total, exponent):
    if exponent == 0:
        return logged
    omitted = np.maximum(0, total[:, None] - logged)
    return np.exp(-exponent * omitted) * success(exponent * logged) / exponent


class Local:
    """One log knapsack per statement serves all price and protection choices."""

    def __init__(self, w, cost, first, cap=192):
        if (
            w.ndim != 2
            or w.shape != first.shape
            or first.dtype != bool
            or w.min() <= 0
            or not np.isfinite(w).all()
        ):
            raise ValueError("Require strictly positive weights and a reference display")
        self.axis = idx = np.arange(w.shape[1])
        self.cost = cost
        self.w = w
        self.first = first
        self.require = first.any(0)
        self.initial = success((w * first).sum(0))
        self.log = np.empty((len(idx), cap + 1))
        self.trace = np.empty((len(idx), cap + 1, len(w)), bool)
        widths = np.arange(cap + 1)
        for j in idx:
            self.log[j], self.trace[j] = add_best(w[:, j], cost, widths)
        self.hit = success(self.log)
        self.merit = {}
        self.level = {}
        self.offset = {}
        self.total = w.sum(0)

    def threshold(self, pct):
        if pct not in FLOORS:
            raise ValueError("Unknown protection level")
        if pct not in self.level:
            if pct == 0:
                low = np.zeros(len(self.axis), "i")
            else:
                required = self.initial * max(pct, 0) / 100
                good = ((self.hit >= required[:, None] - 1e-12) & (self.log > 0)) | ~self.require[
                    :, None
                ]
                if not good.any(1).all():
                    raise ValueError("Cannot reach requested floor")
                low = good.argmax(1).astype("i")
            self.level[pct] = low
        return self.level[pct]

    def assign(self, spec, cash):
        spec.check()
        if spec.power not in self.merit:
            self.merit[spec.power] = transformed(self.log, self.total, spec.power / 100)
        key = spec.power, spec.bonus
        if key not in self.offset:
            u = self.merit[spec.power] + spec.bonus / 100 * self.hit
            self.offset[key] = np.floor(u * SCALE + 0.5).astype("i8")
        lo = self.threshold(spec.floor)
        fit = choose(self.offset[key], lo, cash)
        mask = self.trace[self.axis, fit.widths].T.copy()
        p = success((self.w * mask).sum(0))
        if (
            (p < self.initial * max(spec.floor, 0) / 100 - 1e-12).any()
            or (spec.floor and (self.require & ~mask.any(0)).any())
            or not np.array_equal(self.cost @ mask, fit.widths)
        ):
            raise ArithmeticError("Floor violation")
        return mask, fit


def anchor(w, c, first, within):
    """Retain the cheapest first excerpt or the cheapest segment in the document."""
    present = first.any(0)
    eligible = first if within else np.broadcast_to(present, first.shape)
    low = np.where(eligible, c[:, None], np.inf).min(0)
    top = np.where(eligible & (c[:, None] == low), w, -np.inf).argmax(0)
    ans = np.zeros_like(first)
    ans[top[present], np.flatnonzero(present)] = True
    return ans


def compare_one(p, c, options, extra=OTHER):
    w = weight(p)
    n, k = p.shape
    c = integers(c, 1, 2**31 - 1, n)
    requested = [r for r in extra if r not in ("cheapest", "anchorlog")]
    masks = compare(p, c, requested)[0]
    fixed = masks["fixed"]
    cap = measure(fixed, c).sum(1)
    limits = np.broadcast_to(4 * LIMITS[:, None], (3, k))
    worker = Local(w, c, fixed[0], int(limits[0, 0]))
    kept = {}

    def complete(mask):
        key = mask.tobytes()
        if key not in kept:
            z = np.empty_like(fixed)
            z[0] = mask
            for t in (1, 2):
                z[t] = priced(w, c, limits[t], cap[t], 1.0, z[t - 1].astype("i")).mask
            valid(z, c, cap, limits)
            kept[key] = z
        return kept[key]

    for name in extra:
        if name in ("cheapest", "anchorlog"):
            initial = anchor(w, c, fixed[0], name == "cheapest")
            mask = priced(
                w, c, limits[0], cap[0], 1.0 if name == "cheapest" else 0.0, initial.astype("i")
            ).mask
            masks[name] = complete(mask)
        yield name, masks[name], None
    for name, u in options.items():
        first, fit = worker.assign(u, cap[0])
        yield name, complete(first), fit
