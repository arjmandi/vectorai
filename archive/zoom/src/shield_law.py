"""Exact rate certificates for checks on a group hidden behind full reader calls."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import ceil, expm1

import numpy as np

from .sentry_coin import D, Schedule, certify

DELTA = Fraction(1, 40)
GRID = 256
ORDER = 160
LEVELS = (1, 2, 4, 8)
TARGETS = (1, 2, 5, 10)
RULES = ("original", "tight", "warm", "immediate", "gate", "fixed", "known")
OFF = D + 1


def grid_terms(m, k):
    """Integer-scaled partial sums and upper bound for exp(m/256) from §605."""
    if type(m) is not int or not 1 <= m <= (GRID * 50) or k not in LEVELS:
        raise ValueError("Check rational grid")
    x = 1
    low = 1
    top = 1
    w = 1
    for i in range(1, ORDER + 1):
        x *= m
        w *= GRID * i
        low = low * GRID * i + x
        top = top * GRID * i + (x if i < k else 0)
    # e^t <= low/w + term_161/(1-t/162)
    q = (ORDER + 1) * ((ORDER + 2) * GRID - m)
    return Fraction(top, low), Fraction(low * q + x * m * (ORDER + 2), w * q)


@lru_cache(maxsize=32)
def clock(k):
    if k not in LEVELS:
        raise ValueError("Unknown group length")
    lo, hi = 0, GRID * 50
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if grid_terms(mid, k)[0] <= DELTA:
            hi = mid
        else:
            lo = mid
    prob, upper = grid_terms(hi, k)
    if prob > DELTA or grid_terms(hi - 1, k)[0] <= DELTA:
        raise ArithmeticError("Inconsistent hazard")
    return hi, prob, upper


@lru_cache(maxsize=12000)
def rate(k, allow):
    """Round upward. Use expm1 only to start the exact integer search."""
    if type(allow) is not int or allow < 0:
        raise ValueError("Invalid group allowance")
    t, _, bound = clock(k)
    steps = allow + 1
    rhs = bound.denominator * D**steps

    def safe(j):
        return (D - j) ** steps * bound.numerator <= rhs

    z = max(1, min(D, ceil(-D * expm1(-t / (GRID * steps)))))
    while not safe(z):
        z += 1
    while z > 1 and safe(z - 1):
        z -= 1
    if not 1 <= z <= D or not safe(z) or safe(z - 1):
        raise ArithmeticError("Incorrect rounding")
    return z


def allowance(completed, percent):
    if type(completed) is not int or completed < 0 or percent not in TARGETS:
        raise ValueError("Use a nonnegative observed count and a registered percentage")
    return completed * percent // (100 - percent)


@dataclass(frozen=True)
class Guard:
    overall: Schedule
    rule: str
    percent: int = 5
    k: int = 2
    known_count: int | None = None

    def __post_init__(self):
        if (
            self.k not in LEVELS
            or self.percent not in TARGETS
            or self.rule not in RULES
            or self.overall.denominator != D
        ):
            raise ValueError("Unknown policy")
        if (self.rule == "known") != (self.known_count is not None) or (
            self.known_count is not None
            and (type(self.known_count) is not int or self.known_count < 0)
        ):
            raise ValueError("Only the oracle may receive a final membership count")
        self.overall.verify(Fraction(1, 20) if self.rule == "original" else DELTA)

    @property
    def active(self):
        return self.rule not in ("original", "tight")

    @property
    def reference(self):
        if self.rule != "known":
            raise ValueError("No complete membership information")
        return certify(self.k, 1, self.known_count * self.percent // 100, delta=DELTA)

    @property
    def name(self):
        return f"warm_{self.percent}_{self.k}" if self.rule == "warm" else self.rule

    def member_rate(self, completed):
        available = allowance(completed, self.percent)
        if not self.active:
            return 0
        if self.rule == "known":
            return self.reference.rates[0]
        if self.rule in ("warm", "fixed") and available == 0:
            return OFF
        numerator = rate(self.k, 1 if self.rule == "fixed" else available)
        if self.rule == "gate" and 4 * numerator >= 3 * D:
            return OFF
        return numerator

    def table(self, n):
        return np.fromiter((self.member_rate(i) for i in range(n + 1)), dtype="i", count=n + 1)


def choices(law, h):
    tight = certify(law.stages, law.base, law.allow, delta=DELTA)
    return [
        Guard(law, "original"),
        Guard(tight, "tight"),
        *(Guard(tight, "warm", 5, k) for k in LEVELS),
        *(Guard(tight, "warm", pct) for pct in TARGETS if pct != 5),
        *(Guard(tight, key) for key in ("immediate", "gate", "fixed")),
        Guard(tight, "known", known_count=h),
    ]
