"""Exact probability-supported releases for independent Bernoulli marks.

An input float is a dyadic rational. All decisions use integers, even though a
fast conservative test resolves most comparisons without full-size powers.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import cmp_to_key
from math import frexp, gcd
from operator import index

import numpy as np

from .claim_mask import integers, probability


@dataclass
class Work:
    order_checks: int = 0
    powers: int = 0
    resort: int = 0
    joins: int = 0
    decisions: int = 0
    products: int = 0
    queries: int = 0
    exact_queries: int = 0


def complement(p):
    u, v = float(p).as_integer_ratio()
    return v - u, v.bit_length() - 1


def direct_product(p, indices):
    """Odd numerator and power of two in the denominator of a survival probability."""
    terms = [complement(p[k]) for k in indices]
    shift = sum(s for _, s in terms)
    vals = [u for u, _ in terms]
    while len(vals) > 1:
        vals = [a * b for a, b in zip(vals[::2], vals[1::2], strict=False)] + (
            vals[-1:] if len(vals) % 2 else []
        )
    return vals[0] if vals else 1, shift


def log_bound(k, shift, cost, terms=None):
    """Enclose 2^shift times -log(1-k/2^shift)/cost by integers."""
    if k == 0:
        return 0, 0
    unit = 1 << shift
    if terms is None:
        terms = min(45, 1 + 76 // max(1, shift - k.bit_length()))
    power = k
    total = 0
    for j in range(1, terms + 1):
        total += power // j
        power = (power * k) >> shift
    # After j products the scaled power has been rounded down by less than j.
    residue = ((power + terms + 1) << shift) // ((terms + 1) * (unit - k))
    return total // cost, (total + 2 * terms + residue + cost) // cost


def order_keys(p, c, work):
    active = np.flatnonzero(p).tolist()
    if not active:
        return []
    if min(c) == max(c):
        return sorted(active, key=p.__getitem__, reverse=True)
    shift = max(124, 96 - frexp(float(p[p > 0].min()))[1])
    bounds = []
    for v, fee in zip(p, c, strict=True):
        u, d = float(v).as_integer_ratio()
        bits = d.bit_length() - 1
        if bits > shift:
            raise ArithmeticError("An input was not exactly representable")
        bounds.append(log_bound(u << (shift - bits), shift, fee))
    active.sort(key=lambda i: bounds[i][0], reverse=True)

    def comparison(i, j):
        work.order_checks += 1
        if bounds[i][0] > bounds[j][1]:
            return -1
        if bounds[j][0] > bounds[i][1]:
            return 1
        if c[i] == c[j]:
            if p[i] != p[j]:
                return -1 if p[i] > p[j] else 1
            return i - j
        work.powers += 1
        x, k = complement(p[i])
        y, h = complement(p[j])
        g = gcd(c[i], c[j])
        a, b = c[j] // g, c[i] // g
        # Order by (1-p_i)^a versus (1-p_j)^b. Extremely large exponents
        # use tighter logarithm intervals first to avoid giant temporaries.
        if max(k * a, h * b) > 2_000_000:
            width = shift * 2
            # The odd numerators imply equality is impossible if k*a != h*b.
            # When these are equal, coprimality bounds a and b by 1074.
            while True:
                li, hi = scaled_log_bounds(x, k, width, c[i])
                lj, hj = scaled_log_bounds(y, h, width, c[j])
                if li > hj or lj > hi:
                    return -1 if li > hj else 1
                width *= 2
        e = k * a - h * b
        left = (x**a) << max(0, -e)
        right = (y**b) << max(0, e)
        if left == right:
            return i - j
        return -1 if left < right else 1

    def sorted_ok():
        return all(comparison(active[j - 1], active[j]) < 0 for j in range(1, len(active)))

    if not sorted_ok():
        work.resort = 1
        active.sort(key=cmp_to_key(comparison))
        if not sorted_ok():
            raise ArithmeticError("Could not verify price order")
    return active


def scaled_log_bounds(num, bits, width, cost):
    """Scaled -log(num/2^bits), with powers of two removed for fast convergence."""
    r = bits - num.bit_length()
    if r < 0:
        raise ValueError("Positive probability required")
    # num / 2^(bits-r) belongs to [1/2,1).
    x = (1 << width) - (num << (width - bits + r))
    a, b = log_bound(x, width, 1, width)
    c, d = log_bound(1 << (width - 1), width, 1, width)
    return (a + r * c) // cost, (b + r * d + cost - 1) // cost


def forced_merge(p, order, left, mid, right, a, b):
    """Decide whether the first block's slope fails to exceed the second one's."""
    x, k = direct_product(p, order[left:mid])
    y, h = direct_product(p, order[mid:right])
    return b * ((1 << k) - x) * y <= (a * ((1 << h) - y)) << k


@dataclass
class Certified:
    prob: np.ndarray
    order: np.ndarray
    ends: np.ndarray
    costs: np.ndarray
    shift: int
    lower: list
    upper: list
    work: Work

    def at(self, k):
        if not 0 <= index(k) < len(self.ends):
            raise IndexError("Unknown display")
        z = np.zeros(len(self.prob), bool)
        z[self.order[: self.ends[k]]] = True
        return z

    def exact(self, k):
        """Switch after view k. Rare fallback, its exact width scales with suffix size."""
        if not 0 <= index(k) < len(self.lower):
            raise IndexError("Unknown switch")
        left_low, h = self.ends[k : k + 2]
        x, a = direct_product(self.prob, self.order[left_low:h])
        y, b = direct_product(self.prob, self.order[h:])
        fee = int(self.costs[k + 1] - self.costs[k])
        return Fraction(((1 << a) - x) * y, fee << (a + b))

    def locate(self, price):
        """An exact crossing query, including equality, for a rational or finite float."""
        try:
            t = Fraction(price)
        except (OverflowError, TypeError, ZeroDivisionError) as err:
            raise ValueError("Require a nonnegative rational price") from err
        if t < 0:
            raise ValueError("Nonnegative price required")
        self.work.queries += 1
        if not t:
            return len(self.lower)
        num, den = t.numerator << self.shift, t.denominator
        lo, hi = 0, len(self.lower)
        while lo < hi:
            k = (lo + hi) // 2
            if self.lower[k] * den > num:
                take = True
            elif self.upper[k] * den <= num:
                take = False
            else:
                self.work.exact_queries += 1
                take = self.exact(k) > t
            if take:
                lo = k + 1
            else:
                hi = k
        return lo

    def open(self, price):
        return self.at(self.locate(price))


def certify(p, cost, precision=None):
    """Compute every supported view. The optional precision only affects performance."""
    x = probability(p).copy()
    cost = integers(cost, 1, 2**31 - 1, len(x)).tolist()
    stats = Work()
    order = order_keys(x, cost, stats)
    width = max(144, 104 - frexp(float(x[x > 0].min()))[1]) if order else 144
    if precision is not None:
        width = index(precision)
    if width < 1:
        raise ValueError("Positive interval width required")
    scale = 1 << width
    # Block state is its start, its full cost, and bounds on the chance
    # of at least one requirement. No subtraction of two absolute scores.
    stack = []
    for h, i in enumerate(order):
        num, den = float(x[i]).as_integer_ratio()
        low, rem = divmod(num << width, den)
        high = low + int(rem != 0)
        start = h
        fee = cost[i]
        while stack:
            left, a, left_low, u = stack[-1]
            stats.decisions += 1
            if fee * left_low * (scale - high) > (a * high) << width:
                break
            if fee * u * (scale - low) > (a * low) << width:
                stats.products += 1
                if not forced_merge(x, order, left, start, h + 1, a, fee):
                    break
            stack.pop()
            stats.joins += 1
            start = left
            fee += a
            low += left_low - ((low * left_low + scale - 1) >> width)
            high += u - ((high * u) >> width)
        stack.append((start, fee, low, high))
    lo, hi = [], []
    after_lo = after_hi = scale
    ends = np.empty(len(stack) + 1, np.int64)
    fees = np.empty(len(stack) + 1, np.int64)
    ends[-1], fees[-1] = len(order), 0
    for j in reversed(range(len(stack))):
        start, a, left_low, u = stack.pop()
        ends[j], fees[j] = start, a
        lo.append((left_low * after_lo) // (a << width))
        hi.append((u * after_hi + (a << width) - 1) // (a << width))
        after_lo = (after_lo * (scale - u)) >> width
        after_hi = (after_hi * (scale - left_low) + scale - 1) >> width
    lo.reverse()
    hi.reverse()
    fees[1:] = np.cumsum(fees[:-1])
    fees[0] = 0
    return Certified(x, np.asarray(order, np.int64), ends, fees, width, lo, hi, stats)
