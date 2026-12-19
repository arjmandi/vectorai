"""Exact finite-stream audit design. No observation or statistical fit enters the certificate."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

D = 2**20
OPTIONS = tuple(
    (stages, base) for stages in (1, 2, 4, 8) for base in (1, 2) if stages > 1 or base == 1
)


def check(rate, den):
    if (
        type(den) is not int
        or den < 1
        or not rate
        or any(type(k) is not int or not 1 <= k <= den for k in rate)
    ):
        raise ValueError("Invalid audit rate")


def bound(rate, allow, den=D):
    """Fraction for the sum of geometric failure counts. See §597."""
    check(rate, den)
    if type(allow) is not int or allow < 0:
        raise ValueError("Check error allowance")
    row = [1] + [0] * allow
    for hit in rate:
        other = den - hit
        row[0] *= hit
        for r in range(1, len(row)):
            row[r] = hit * row[r] + other * row[r - 1]
    total = 0
    for value in row:
        total = den * total + value
    return 1 - Fraction(total, den ** (allow + len(rate)))


def ladder(first, steps, base, den=D):
    check((first,), den)
    if type(steps) is not int or steps < 1 or type(base) is not int or base < 1:
        raise ValueError("Check schedule")
    rates = []
    for j in range(steps):
        num = first * base**j
        z = den - first + num
        rates.append((num * den + z - 1) // z)
    return tuple(rates)


@dataclass(frozen=True)
class Schedule:
    rates: tuple[int, ...]
    base: int
    allow: int
    denominator: int
    failure: Fraction

    @property
    def probs(self):
        return tuple(v / self.denominator for v in self.rates)

    @property
    def stages(self):
        return len(self.rates)

    @property
    def expected_limit(self):
        return sum(Fraction(self.denominator - r, r) for r in self.rates)

    def verify(self, delta=Fraction(1, 20)):
        d, k = self.denominator, self.rates[0]
        if (
            self.rates != ladder(k, self.stages, self.base, d)
            or self.failure != bound(self.rates, self.allow, d)
            or self.failure > delta
        ):
            raise ArithmeticError("Invalid certificate")
        if k > 1 and bound(ladder(k - 1, self.stages, self.base, d), self.allow, d) <= delta:
            raise ArithmeticError("Nonminimal first rate")


@lru_cache(maxsize=256)
def certify(steps, base, allow, den=D, delta=Fraction(1, 20)):
    if not isinstance(delta, Fraction) or not 0 < delta < 1:
        raise ValueError("Need an exact nontrivial tail budget")
    check((1,), den)
    lo, hi = 0, den
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if bound(ladder(mid, steps, base, den), allow, den) <= delta:
            hi = mid
        else:
            lo = mid
    rates = ladder(hi, steps, base, den)
    result = Schedule(rates, base, allow, den, bound(rates, allow, den))
    result.verify(delta)
    return result


@dataclass
class Counter:
    law: Schedule
    n: int

    def __post_init__(self):
        if type(self.n) is not int or not 0 <= self.law.allow < self.n:
            raise ValueError("Need a stream length and absolute allowance")
        self.law.verify()
        self.caught = 0
        self.served = 0
        self.audits = 0
        self.offered = 0

    @property
    def done(self):
        return self.caught == self.law.stages

    def reply(self, proposal, complete, coin):
        """Both callables are lazy. A missing proposal or exhausted stream always finishes."""
        if self.served >= self.n:
            raise ValueError("Unexpected extra request")
        self.served += 1
        if self.done or proposal is None:
            return complete()
        k = coin(self.law.denominator)
        if type(k) is not int or k < 0 or k >= self.law.denominator:
            raise ValueError("Invalid uniform integer")
        self.offered += 1
        if k >= self.law.rates[self.caught]:
            return proposal
        actual = complete()
        self.audits += 1
        if actual != proposal:
            self.caught += 1
        return actual
