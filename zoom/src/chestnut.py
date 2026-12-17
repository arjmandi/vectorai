"""Worst local error and its minimizer for live attention mixed with stored keys."""

from bisect import bisect_left
from dataclasses import dataclass
from math import copysign, isfinite, sqrt

from .rowan import check


@dataclass(frozen=True)
class Risk:
    # Normalize errors by a positive upper bound on the diameter of observed values.
    u: float
    a: float
    b: float
    e: float

    def __post_init__(self):
        check(
            all(map(isfinite, (self.u, self.a, self.b, self.e)))
            and 0 <= self.u <= 1
            and 0 < self.a <= self.b
            and self.e >= 0
        )

    @property
    def constants(self):
        l0 = 1 - self.u
        p = self.a * self.u
        q = self.b * self.u
        d = q - p
        t = l0 + p
        f = l0 + q
        return l0, p, q, d, t, f, q * t + self.e * l0 * d, p * f + self.e * l0 * d

    @property
    def bracket(self):
        _, p, q, _, t, f, _, _ = self.constants
        return p / t, q / f

    def share(self, multiplier):
        check(multiplier >= 0 and isfinite(multiplier) and (self.u < 1 or multiplier > 0))
        v = self.u * multiplier
        return v / (1 - self.u + v)

    def options(self, w):
        check(0 <= w <= 1 and (self.u > 0 or w == 0) and (self.u < 1 or w == 1))
        l0, p, q, d, t, f, g, h = self.constants

        def at(z):
            if w == 0 or d == 0:
                return 1.0
            return max(0.0, min(1.0, (sqrt(z / w) - t) / d))

        x, y = at(g), at(h)
        peak = x * (q / (t + d * x) - w) + self.e * (p + d * x) / (t + d * x)
        other = (1 - y) * (w - p / (t + d * y)) + self.e * (p + d * y) / (t + d * y)
        live = w + (self.e - 1) * q / f
        return ((peak, x), (other, y), (live, 1.0))

    def risk(self, w):
        if self.a == self.b:
            check(0 <= w <= 1 and (self.u > 0 or w == 0) and (self.u < 1 or w == 1))
            s = self.bracket[0]
            return abs(w - s) + self.e * s
        return max(self.options(w))[0]

    def difference(self, w):
        if self.a == self.b:
            return self.bracket[0] - w
        a, b, _ = self.options(w)
        return a[0] - b[0]

    def bisect(self, n=48):
        check(type(n) is int and n >= 0)
        low, high = self.bracket
        if low == high:
            return low
        for _ in range(n):
            x = (low + high) * 0.5
            if self.difference(x) >= 0:
                low = x
            else:
                high = x
        return (low + high) * 0.5

    def grid(self, n):
        check(type(n) is int and n >= 1)
        low, high = self.bracket
        return min((low + (high - low) * (j / n) for j in range(n + 1)), key=self.risk)

    def finite(self):
        low, high = self.bracket
        if low == high:
            return low
        _, _, _, d, t, f, g, h = self.constants
        cuts = sorted(
            {low, high} | {v / z**2 for z in (t, f) for v in (g, h) if low < v / z**2 < high}
        )

        def polynomial(v, x):
            # M(v,w) in descending powers of sqrt(w), at the branch identified by x.
            if v >= x * f * f:
                return f, 0.0, v / f
            if v <= x * t * t:
                return t, 0.0, v / t
            return 0.0, 2 * sqrt(v), 0.0

        roots = cuts.copy()
        for l0, r in zip(cuts[:-1], cuts[1:], strict=True):
            mid = (l0 + r) * 0.5
            a, b, c = polynomial(g, mid)
            z, y, j = polynomial(h, mid)
            for x in quadratic(z - a - d, y - b, d + j - c):
                if x >= 0 and l0 <= x * x <= r:
                    roots.append(x * x)
        return min(roots, key=lambda w: abs(self.difference(w)))

    def witness(self, w):
        """One live position and a split of the observed stored share into at most two sites."""
        _, x = max(self.options(w)) if self.a != self.b else (None, 1.0)
        return (self.u * x, self.u * (1 - x)), (self.b, self.a)

    def direct(self, w, masses, factors):
        check(
            abs(sum(masses) - self.u) < 1e-12
            and len(masses) == len(factors)
            and all(v >= 0 for v in masses)
        )
        check(all(self.a <= v <= self.b for v in factors))
        if self.u == 0:
            check(w == 0)
            return 0.0
        actual = [p * h for p, h in zip(masses, factors, strict=True)]
        total = sum(actual)
        z = 1 - self.u + total
        stored = total / z
        tv = 0.5 * (
            abs(w - stored)
            + sum(abs(x / z - p * w / self.u) for p, x in zip(masses, actual, strict=True))
        )
        return tv + self.e * stored


def quadratic(a, b, c):
    if not a:
        return [] if not b else [-c / b]
    d = b * b - 4 * a * c
    if d < 0:
        return []
    q = -0.5 * (b + copysign(sqrt(d), b))
    return [q / a, c / q] if q else [0.0]


def sums(counts):
    """Sorted attainable cached fractions for positive integer masses."""
    counts = tuple(counts)
    check(counts and all(type(n) is int and n > 0 for n in counts))
    state = 1
    for n in counts:
        state |= state << n
    total = sum(counts)
    raw = state.to_bytes((total + 8) // 8, "little")
    return tuple(i / total for i in range(total + 1) if raw[i // 8] & (1 << i % 8))


@dataclass(frozen=True)
class Sites:
    menu: tuple[float, ...]

    def __post_init__(self):
        check(len(self.menu) >= 2 and self.menu[0] == 0.0 and self.menu[-1] == 1.0)
        check(all(a < b for a, b in zip(self.menu, self.menu[1:], strict=False)))

    @property
    def gap(self):
        return max(b - a for a, b in zip(self.menu, self.menu[1:], strict=False))

    def risk(self, r, w):
        if r.a == r.b:
            return r.risk(w)
        (_, x), (_, y), (ans, _) = r.options(w)
        _, p, q, d, t, _, _, _ = r.constants
        for star in (x, y):
            j = bisect_left(self.menu, star)
            for v in self.menu[max(0, j - 1) : j + 1]:
                z = t + d * v
                e = r.e * (p + d * v) / z
                ans = max(ans, v * (q / z - w) + e, (1 - v) * (w - p / z) + e)
        return ans

    def bound(self, r):
        _, _, _, d, t, _, g, _ = r.constants
        return g * d * self.gap**2 / (4 * t**3)
