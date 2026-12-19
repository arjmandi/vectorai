"""Independent exact optimization for the four-source reading experiment."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm

import numpy as np


def as_fraction(v):
    if isinstance(v, (np.integer, int)):
        return F(int(v))
    if isinstance(v, (np.floating, float)):
        return F.from_float(float(v))
    if isinstance(v, F):
        return v
    raise TypeError("Expected integer, binary64 estimate or exact rational grade")


@dataclass(frozen=True)
class Plan:
    index: np.ndarray
    paid: int
    utility: F
    cap: int
    floor: int


@dataclass(frozen=True)
class Frontier:
    """Costs and strictly increasing gains. Codes retain a witness for every point."""

    work: int
    width: int
    scale: int
    maximum: int
    fees: tuple
    values: tuple
    codes: tuple

    def choose(self, cap=None, minimum=None):
        if cap is None:
            cap = self.maximum
        if not isinstance(cap, (int, np.integer)) or not 0 <= cap <= self.maximum:
            raise ValueError("Check requested allowance")
        limit = max(int(cap), self.fees[0])
        last = bisect_right(self.fees, limit) - 1
        if minimum is not None:
            from bisect import bisect_left

            target = as_fraction(minimum) * self.scale
            goal = -(-target.numerator // target.denominator)
            selected = bisect_left(self.values, goal)
            if selected > last:
                raise ValueError("Target out of reach")
        else:
            selected = last
        code = self.codes[selected]
        output = np.empty(self.work, int)
        for i in reversed(range(self.work)):
            code, output[i] = divmod(code, self.width)
        if code:
            raise ArithmeticError("Invalid decision code")
        return Plan(
            output,
            self.fees[selected],
            F(self.values[selected], self.scale),
            limit,
            self.fees[0],
        )


def merge(points):
    """For identical price and value favor the lexicographically earliest choices."""
    best = None
    for cost in sorted(points):
        gain, code = points[cost]
        if best is None or gain > best:
            yield cost, gain, code
            best = gain


def insert(points, cost, gain, code):
    old = points.get(cost)
    if old is None or gain > old[0] or (gain == old[0] and code < old[1]):
        points[cost] = (gain, code)


def build(cost, utility, maximum, allow=None):
    """Integer hull of attainable pairs, including nonconvex efficient points.

    At fixed cost collapse equal choices first. A cheaper partial solution
    of at least the same value dominates for *every* common continuation.
    No convexification, numerical tolerances or rounding are involved.
    """
    fees = np.asarray(cost)
    values = np.asarray(utility, dtype=object)
    legal = np.ones_like(fees, bool) if allow is None else np.asarray(allow)
    if (
        fees.ndim != 2
        or not fees.size
        or fees.dtype.kind not in "iu"
        or fees.min() < 0
        or fees.shape != values.shape
        or legal.shape != fees.shape
        or legal.dtype.kind != "b"
        or not legal.any(axis=1).all()
        or not isinstance(maximum, (int, np.integer))
        or maximum < 0
    ):
        raise ValueError("Check decisions and allowance")
    n, m = fees.shape
    data = [
        [(int(fees[i, j]), as_fraction(values[i, j]), j) for j in range(m) if legal[i, j]]
        for i in range(n)
    ]
    scale = lcm(*(x.denominator for opts in data for _, x, _ in opts))
    base = [min(f for f, _, _ in opts) for opts in data]
    floor = sum(base)
    slack = max(0, int(maximum) - floor)
    active = [(0, 0, 0)]
    for opts, least in zip(data, base, strict=True):
        temp = {}
        for price, x, j in opts:
            if price - least <= slack:
                insert(temp, price - least, x.numerator * (scale // x.denominator), j)
        choices = list(merge(temp))
        updated = {}
        for c, v, code in active:
            start = code * m
            for extra, delta, j in choices:
                if c + extra > slack:
                    break
                insert(updated, c + extra, v + delta, start + j)
        active = list(merge(updated))
    fees_out, values_out, codes = zip(*active, strict=True)
    return Frontier(
        n, m, scale, int(maximum), tuple(p + floor for p in fees_out), values_out, codes
    )


def one(bill, score):
    fees = np.asarray(bill)
    if fees.ndim != 2 or fees.shape[1] != 16:
        raise ValueError("Need sixteen screens")
    allow = np.ones_like(fees, bool)
    allow[:, 0] = False
    return build(fees, score, int(fees[:, 15].sum()), allow)


def extra(bill, plan, score, unknown=None):
    """Use a first, paid choice and differences from that choice.

    On the diagonal this score and cost are both set to zero.
    """
    n = len(bill)
    fees = np.array(bill, copy=True)
    gain = np.array(score, dtype=object, copy=True)
    if (
        fees.shape != (n, 16)
        or gain.shape != fees.shape
        or plan.index.shape != (n,)
        or not np.all((plan.index >= 1) & (plan.index < 16))
        or sum(int(fees[i, a]) for i, a in enumerate(plan.index)) != plan.paid
    ):
        raise ValueError("Check initial plan and proposed amendments")
    denied = np.asarray(unknown) if unknown is not None else None
    if denied is not None and (denied.shape != (n,) or denied.dtype.kind != "b"):
        raise ValueError("Need one abstention flag per first answer")
    legal = np.zeros_like(fees, bool)
    for i, a in enumerate(plan.index):
        if denied is None:
            for j in range(a + 1, 16):
                legal[i, j] = j & a == a
        elif denied[i]:
            legal[i, 15] = True
            gain[i, 15] = 1
        legal[i, a] = True
        gain[i, a] = 0
        fees[i, a] = 0
    return build(fees, gain, max(0, int(np.asarray(bill)[:, 15].sum()) - plan.paid), legal)


def verify(plan, original, utility):
    """Record both bills. Differences involving exact score ties are retained."""
    rows = np.arange(len(plan.index))
    floats = np.asarray(utility, dtype=object)
    if plan.floor != original.floor or plan.cap != original.cap:
        raise ArithmeticError("Optimizers used different feasible sets")
    f = sum(map(as_fraction, floats[rows, original.index]), F(0))
    x = sum(map(as_fraction, floats[rows, plan.index]), F(0))
    if x != plan.utility:
        raise ArithmeticError("Incorrect exact objective")
    return dict(
        exact_paid=plan.paid,
        float_paid=original.paid,
        paid_delta=plan.paid - original.paid,
        different=int(np.sum(plan.index != original.index)),
        exact_delta=float(x - f),
        equal=int(x == f),
        roundoff=float(f) - original.utility,
    )
