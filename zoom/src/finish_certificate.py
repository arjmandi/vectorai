"""Independent integer enclosure for the score of an actual book window.

The binary input floats are taken as exact dyadic constants. All inequalities
used in the certificate use integer arithmetic. This file never evaluates a
floating-point root to prove a comparison.
"""

from dataclasses import dataclass
from math import isfinite, isqrt

import numpy as np


def root(n, k):
    """Floor of the positive kth root. Integer Newton iteration from above."""
    if type(n) is not int or n < 0 or k not in (1, 2, 3, 4):
        raise ValueError("Check degree and integer radicand")
    if n == 0 or k == 1:
        return n
    if k == 2:
        return isqrt(n)
    if k == 4:
        return isqrt(isqrt(n))
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        v = ((k - 1) * x + n // x ** (k - 1)) // k
        if v >= x:
            if not x**k <= n < (x + 1) ** k:
                raise ArithmeticError("Integer root failed")
            return x
        x = v


def scaled(v):
    row = [float(x) for x in v]
    if not row or any(not isfinite(y) or y < 0 for y in row):
        raise ValueError("Expected finite nonnegative numbers")
    ratios = [x.as_integer_ratio() for x in row]
    denominator = max(d for _, d in ratios)
    return [x * (denominator // d) for x, d in ratios], denominator


def mul(e, x):
    return [1, e[1] + x, e[2] + e[1] * x, e[3] + e[2] * x, e[4] + e[3] * x]


def ceildiv(p, q):
    return -((-p) // q)


def bracket(z, k, bits):
    m = z << (k * bits)
    a = root(m, k)
    return a, a + int(a**k < m)


@dataclass(frozen=True)
class Proof:
    lower: int
    upper: int
    rival: int
    full: int
    unit: int

    @property
    def exact(self):
        return self.rival <= self.lower

    @property
    def error(self):
        return max(0, self.rival - self.lower)

    def within(self, numer=1, denom=200):
        if type(numer) is not int or type(denom) is not int or numer < 0 or denom < 1:
            raise ValueError("Use a nonnegative rational tolerance")
        return self.error * denom <= numer * self.full


class Enclosure:
    """A positive homogeneous sum of rooted elementary polynomials."""

    def __init__(self, field, bits=40):
        if not isinstance(bits, int) or not 1 <= bits <= 128:
            raise ValueError("Use one to 128 guard bits")
        self.w, self.W = scaled(field.w)
        self.b, self.B = scaled(field.root)
        self.r, self.R = scaled(field.linear)
        self.bits = bits
        self.unit = 1 << bits
        self.n = len(self.w)
        if min(self.w) <= 0 or len(self.b) != 4 or len(self.r) != self.n:
            raise ValueError("Check polynomial coefficients")

    def interval(self, exposure):
        s, S = scaled(exposure)
        if len(s) != self.n or max(s) > S:
            raise ValueError("Check exposure")
        e = [1, 0, 0, 0, 0]
        acc = 0
        for w, r, y in zip(self.w, self.r, s, strict=True):
            acc += r * y
            e = mul(e, w * y)
        lo = acc * self.unit // (self.R * S)
        hi = ceildiv(acc * self.unit, self.R * S)
        d = self.B * self.W * S
        for h, b in enumerate(self.b, 1):
            if b and e[h]:
                low, high = bracket(e[h], h, self.bits)
                lo += low * b // d
                hi += ceildiv(high * b, d)
        return lo, hi

    def majorant(self, trial):
        x, X = scaled(trial)
        if len(x) != self.n or min(x) <= 0 or max(x) > X:
            raise ValueError("Need a strictly positive tangent")
        z = [v * w for v, w in zip(x, self.w, strict=True)]
        left = [[1, 0, 0, 0, 0]]
        for k in z:
            left.append(mul(left[-1], k))
        e = left[-1]
        factors = {}
        for h, b in enumerate(self.b, 1):
            if b and e[h]:
                _, upper = bracket(e[h], h, self.bits)
                factors[h] = (b * upper, self.B * self.W * h * e[h])
        result = [ceildiv(r * self.unit, self.R) for r in self.r]
        right = [1, 0, 0, 0, 0]
        for i in reversed(range(self.n)):
            for h, (a, b) in factors.items():
                omit = sum(left[i][k] * right[h - 1 - k] for k in range(h))
                result[i] += ceildiv(self.w[i] * omit * a, b)
            right = mul(right, z[i])
        return result

    def verify(self, menus, chosen, budget, tangents):
        take = tuple(int(x) for x in chosen)
        if (
            len(menus) != self.n
            or len(take) != self.n
            or not 0 <= budget <= 4096
            or not len(tangents)
            or any(t < 0 or t >= len(m.cover) for m, t in zip(menus, take, strict=True))
        ):
            raise ValueError("Invalid trace")
        base = [m.cover[t] for m, t in zip(menus, take, strict=True)]
        lo, hi = self.interval(base)
        full, top = self.interval([1] * self.n)
        best_upper = top
        for x in tangents:
            prices = self.majorant(x)
            other = runner(menus, prices, take, budget)
            best_upper = min(other, best_upper)
        return Proof(lo, hi, best_upper, full, self.unit)


def runner(menus, prices, chosen, budget):
    """Largest upper score among all menus except the one retained plan."""
    fees = []
    limits = []
    selected = 0
    bound = 0
    for m, amount, t in zip(menus, prices, chosen, strict=True):
        if (
            type(amount) is not int
            or amount < 0
            or m.fee.dtype.kind not in "iu"
            or len(m.fee) != len(m.cover)
            or len(m.fee) == 0
            or m.fee.min() < 0
            or not 0 <= t < len(m.fee)
            or np.any(m.cover > 1)
        ):
            raise ValueError("Invalid alternate plan")
        coeff, d = scaled(m.cover)
        v = [ceildiv(amount * y, d) for y in coeff]
        fees.append(list(map(int, m.fee)))
        limits.append(v)
        bound += max(v)
        selected += int(m.fee[t])
    if selected > budget:
        raise ValueError("Infeasible proposal")
    if bound >= (1 << 60):
        return wide_runner(fees, limits, chosen, budget)
    # Exact integer Bellman recurrence. Infeasible entries stay strictly negative.
    bad = -(1 << 61)
    diff = np.full(budget + 1, bad, "i8")
    bill = incoming = 0
    for costs, values, t in zip(fees, limits, chosen, strict=True):
        after = np.full(budget + 1, bad, "i8")
        for j, (fee, v) in enumerate(zip(costs, values, strict=True)):
            if fee > budget:
                continue
            np.maximum(after[fee:], diff[: budget + 1 - fee] + v, out=after[fee:])
            if j != t and bill + fee <= budget:
                after[bill + fee] = max(after[bill + fee], incoming + v)
        diff = after
        bill += costs[t]
        incoming += values[t]
    return max(-1, int(diff.max()))


def wide_runner(fees, limits, take, budget):
    """Arbitrary-precision path for very large gradients or requested precision."""
    different = {}
    bill = incoming = 0
    for costs, values, t in zip(fees, limits, take, strict=True):
        after = {}
        for j, (fee, v) in enumerate(zip(costs, values, strict=True)):
            for p, k in different.items():
                if p + fee <= budget:
                    after[p + fee] = max(after.get(p + fee, -1), k + v)
            if j != t and bill + fee <= budget:
                after[bill + fee] = max(after.get(bill + fee, -1), incoming + v)
        different = after
        bill += costs[t]
        incoming += values[t]
    return max(different.values(), default=-1)


def candidate_points(record):
    """Any positive points are valid. Use the best recorded tangent and the proposed plan."""
    v = np.ones(len(record.prices))
    k = int(record.stats[:, 5].argmin())
    for i, plan in enumerate(record.proposals[:k]):
        p = np.array([m.cover[j] for m, j in zip(record.prices, plan, strict=True)])
        t = 2.0 / (i + 3.0)
        v = (1 - t) * v + t * p
    a = record.exposure()
    return [v.clip(1e-20, 1), np.maximum(a, 2.0**-18)]
