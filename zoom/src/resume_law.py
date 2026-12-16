"""A time-uniform guard with the ability to resume after new evidence."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .sentry_coin import D, Schedule
from .sentry_value import learn
from .shield_law import DELTA, allowance

BASE = Fraction(5, 4)
CHARGES = (1, 2, 4, 8)
BASES = (Fraction(9, 8), BASE, Fraction(3, 2), Fraction(2))
FLOORS = (Fraction(1, 100), Fraction(1, 40), Fraction(1, 20))


@dataclass(frozen=True)
class Certificate:
    multiplier: int
    check: int
    limit: int


@lru_cache(maxsize=4096)
def certify(base, charge, constant, s):
    if (
        type(base) is not Fraction
        or base not in BASES
        or type(charge) is not int
        or charge not in CHARGES
        or type(constant) is not bool
        or type(s) is not int
        or s < 1
    ):
        raise ValueError("Check rational parameters and allowance")
    unit = base**charge
    if constant:
        a = 2 * D
        limit = -1
        factor = DELTA * 2**s
        while factor >= 1:
            factor /= unit
            limit += 1
        if not (
            DELTA * 2**s < unit ** (limit + 1) and (limit == -1 or DELTA * 2**s >= unit**limit)
        ):
            raise ArithmeticError("Constant multiplier limit")
    else:
        limit = s // charge
        bound = (base * D) ** s / DELTA
        below, a = D, 80 * D
        while below + 1 < a:
            mid = (below + a) // 2
            if mid**s >= bound:
                a = mid
            else:
                below = mid
        if not (a - 1) ** s < bound <= a**s:
            raise ArithmeticError("Rational root limit")
    z = Fraction(a, D)
    factor = 1 / unit
    prob = (z - 1) / (z - factor)
    check = (D * prob).__ceil__()
    if (
        not 0 < check <= D
        or not Fraction(check - 1, D) < prob <= Fraction(check, D)
        or (D - check) * z + check * factor > D
    ):
        raise ArithmeticError("Rational multiplier")
    return Certificate(a, check, limit)


@dataclass(frozen=True)
class Rule:
    base: Fraction = BASE
    charge: int = 2
    constant: bool = False

    def __post_init__(self):
        certify(self.base, self.charge, self.constant, 1)
        if self.constant and (self.base != BASE or self.charge != 2):
            raise ValueError("Unregistered constant control")

    @property
    def name(self):
        return (
            "constant"
            if self.constant
            else f"base_{self.base.numerator}_{self.base.denominator}_{self.charge}"
        )

    def certificate(self, completed):
        return certify(self.base, self.charge, self.constant, allowance(completed, 5) + 1)

    def table(self, h):
        if type(h) is not int or h < 0:
            raise ValueError("Unknown group size")
        rows = [self.certificate(c) for c in range(h + 1)]
        out = np.asarray([(v.limit, v.check) for v in rows], dtype="i")
        if np.any(np.diff(out[:, 0]) < 0) or np.any(np.diff(out[:, 1]) > 0):
            raise ArithmeticError("Direction of prices")
        return out


def choices():
    return (
        Rule(),
        *(Rule(BASE, k) for k in CHARGES if k != 2),
        *(Rule(b) for b in BASES if b != BASE),
        Rule(constant=True),
    )


def floors(paths, flags):
    """Maximize training savings subject to making few bad offers to the late group."""
    if (
        len(paths) != len(flags)
        or not paths
        or any(
            f.shape != (len(p.score),) or f.dtype != bool for p, f in zip(paths, flags, strict=True)
        )
    ):
        raise ValueError("Misaligned development memberships")
    group = np.concatenate(flags)
    count = int(group.sum())
    if not count:
        raise ValueError("No empirical late questions")
    curve = learn(
        np.vstack([x.score for x in paths]),
        np.vstack([x.bad for x in paths]) & group[:, None],
        np.vstack([x.savings for x in paths]),
    ).tradeoff()
    result = []
    for mass in FLOORS:
        limit = (mass * count).__floor__()
        k = np.flatnonzero(curve.wrong <= limit)[-1]
        result.append(
            dict(
                label=f"limit_{int(1000 * mass)}",
                n=len(group),
                late=count,
                per_thousand=int(1000 * mass),
                allowed=limit,
                errors=int(curve.wrong[k]),
                first=float(curve.cut[k]),
                saved=int(curve.saved[k]),
            )
        )
    return result


@dataclass(frozen=True)
class Policy:
    group: Rule
    overall: Schedule

    def __post_init__(self):
        if self.overall.denominator != D or not isinstance(self.group, Rule):
            raise ValueError("Missing simultaneous certificate")
        self.overall.verify(DELTA)
