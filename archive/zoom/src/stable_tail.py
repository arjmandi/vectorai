"""Minimum-cost online prefill under the conditional arithmetic model of §§628–629."""

from dataclasses import dataclass

from .prefix_order import prefix


@dataclass(frozen=True)
class Schedule:
    keep: int
    ends: tuple
    common: int
    tail: int

    @property
    def length(self):
        return self.ends[-1]

    @property
    def tokens(self):
        return self.length - self.keep

    @property
    def pairs(self):
        return (self.length + self.keep + 1) * self.tokens // 2

    @property
    def sizes(self):
        return tuple(j - i for i, j in zip((self.keep, *self.ends[:-1]), self.ends, strict=True))


@dataclass(frozen=True)
class Threshold:
    cap: int = 512
    minimum: int = 10

    def __post_init__(self):
        if (
            type(self.cap) is not int
            or type(self.minimum) is not int
            or self.minimum < 1
            or self.cap < 2 * self.minimum - 1
        ):
            raise ValueError("Check the range of permitted long blocks")

    def main(self, n):
        if type(n) is not int or n < 0:
            raise ValueError("Check prompt length")
        last = n % self.cap
        return n - last if last < self.minimum else n

    def plan(self, previous, n, shared):
        if (
            any(type(x) is not int for x in (previous, n, shared))
            or n < 1
            or not 0 <= shared <= min(previous, n)
        ):
            raise ValueError("Missing or invalid common prefix")
        main = self.main(n)
        limit = min(self.main(previous), main, shared, n - 1)
        if 0 < main - limit < self.minimum:
            limit = main - self.minimum
        ends = list(range(limit + self.cap, main, self.cap))
        if ends and main - ends[-1] < self.minimum:
            ends[-1] = main - self.minimum
        if main > limit:
            ends.append(main)
        if main < n:
            ends.append(n)
        result = Schedule(limit, tuple(ends), shared, n - main)
        self.verify(result, previous)
        return result

    def verify(self, z, previous):
        n = z.length
        if not (0 <= z.keep <= min(self.main(previous), self.main(n), z.common, n - 1)):
            raise ValueError("Reuse extends outside the guaranteed range")
        if z.tail != n - self.main(n) or (z.tail and z.sizes[-1] != z.tail):
            raise ValueError("Canonical short block changed")
        sizes = z.sizes[:-1] if z.tail else z.sizes
        if any(not self.minimum <= t <= self.cap for t in sizes):
            raise ValueError("A long block would dispatch below the threshold")
        if min(z.common, n - 1) - z.keep > 2 * (self.minimum - 1):
            raise ArithmeticError("Unexpected recomputation")

    def next(self, prior, prompt):
        """Only two consecutive prompts are available to the policy."""
        return self.plan(len(prior), len(prompt), prefix(prior, prompt))
