"""Integer bounds on all displays and price changes in a mixture of two evidence scores."""

from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from .native import extension

BINS = 65536


class Prefix:
    """Integer sums of up to four million 64-bit entries. Use two 32-bit limbs."""

    def __init__(self, x):
        self.lo = np.cumsum(x & ((1 << 32) - 1), dtype=np.uint64)
        self.hi = np.cumsum(x >> 32, dtype=np.uint64)

    def __call__(self, size):
        if not 0 <= size <= self.lo.size:
            raise IndexError(size)
        return int(self.lo[size - 1]) + (int(self.hi[size - 1]) << 32) if size else 0


@dataclass(frozen=True)
class Certificate:
    hidden: int
    start: Q
    stop: Q
    epsilon: Q
    separation: Q
    dominance: Q
    tail: Q
    pieces: int
    witness: int

    @property
    def proved(self):
        return min(self.separation, self.dominance, self.tail) > 0


class IntegerChain:
    """Equal weights and unit costs. Inputs are binary64 probabilities interpreted exactly."""

    def __init__(self, p, q):
        lower, upper, bits, hidden, mass, largest = extension("claim_integer").chain(p, q)
        n, d = np.shape(p)
        self.n, self.d = int(n), int(d)
        self.denominator = self.d << bits
        self.minimum = int(mass.min())
        self.worst = int(mass.argmin())
        self.maximum = int(largest)
        self.hidden = hidden
        self.order = np.argsort(lower, kind="stable")[::-1].copy()
        self.lower, self.upper = lower[self.order], upper[self.order]
        self.lo = Prefix(self.lower)
        self.hi = Prefix(self.upper)
        # A failed comparison means an interval overlap is possible. Never subtract
        # unsigned endpoints before checking the ordering.
        self.gap = 0
        if n > 1 and self.lower[-1] > 0 and np.all(self.lower[:-1] > self.upper[1:]):
            self.gap = int((self.lower[:-1] - self.upper[1:]).min())

    def amount(self, h):
        if h < 0 or h > self.n:
            raise ValueError(h)
        return Q(int(self.hidden[h]), BINS)

    def ceiling(self, h):
        """Upper bound on completion from omitting any h positions."""
        if h == 0:
            return Q(1)
        if h == self.n:
            return Q(0)
        s = self.amount(h)
        # e > 2. Bound the binary exponent in our intermediate certificates.
        upper = Q(1, 1 << min(192, int(s)))
        # Arithmetic-geometric mean, with a conservative exponent cap for cost.
        if h <= 128:
            upper = min(upper, (1 - s / h) ** h)
        return min(upper, 1 / (1 + s))

    def loss_rate(self, start, end):
        """Lower bound on complete credit lost per omitted unit over [start,end]."""
        if not 1 <= start <= end <= self.n:
            raise ValueError("Check omissions")
        mark = Q(self.minimum, self.d * (BINS + end * self.maximum))
        return max(mark, (1 - self.ceiling(start)) / end)

    def partial_rate(self, start):
        return Q(self.lo(self.n) - self.lo(self.n - start), self.denominator * start)

    def late(self, h, a):
        """All sizes over n-h must lie strictly below the chord from n-h to n.

        For each interval of omission counts, use the lower bound on omitted partial
        mass per unit at its smallest count, and a valid lower bound on complete loss
        per unit throughout. Test both a and 1, then interpolate.
        """
        n = self.n
        target = Q(self.denominator - self.lo(n - h), self.denominator * h)
        pending = [(1, h - 1)]
        worst = Q(1)
        count = 0
        while pending:
            start, end = pending.pop()
            count += 1
            floor = self.loss_rate(start, end)
            diff = min(
                floor - Q(1, h),
                a * (floor - Q(1, h)) + (1 - a) * (self.partial_rate(start) - target),
            )
            if diff > 0:
                worst = min(worst, diff)
            elif start == end:
                return diff, count, start
            else:
                mid = (start + end) // 2
                pending.extend(((mid + 1, end), (start, mid)))
        return worst, count, 0

    def prove(self, h, start, stop):
        """Sufficient simultaneous proof for every alpha from start through one."""
        start, stop = Q(start), Q(stop)
        if not 0 <= start <= stop < 1 or not 1 < h < self.n:
            raise ValueError("Check range and cutoff")
        tail, count, witness = self.late(h, start)
        eps = self.ceiling(h)
        separation = (1 - stop) * Q(self.gap, self.denominator) - stop * eps
        dominance = Q(1, self.n) - max(
            eps, (1 - stop) * Q(int(self.upper[0]), self.denominator) + stop * eps
        )
        return Certificate(h, start, stop, eps, separation, dominance, tail, count, witness)

    def values(self, k, proof):
        """Bounds on score plus the number still hidden times the last slope."""
        if not 1 <= k <= self.n - proof.hidden:
            raise ValueError(k)
        left = self.n - k
        a = self.lo(k) + left * int(self.lower[k - 1])
        b = self.hi(k) + left * int(self.upper[k - 1])
        return Q(a, self.denominator), Q(b, self.denominator), (left + 1) * proof.epsilon

    def transition(self, k, proof):
        if not proof.proved:
            raise ValueError("Need a passed certificate")
        a, b, e = self.values(k, proof)
        # The zero score for complete credit is possible. The gap condition and the
        # end chord imply a genuine switch if its bracket lies inside the proved range.
        return max(Q(0), 1 - 1 / a), max(Q(0), (b - 1) / (b - e))

    def supports(self, alpha, proof):
        """Lower and upper count of proper prefixes with a positive price interval."""
        alpha = Q(alpha)
        if alpha == 0 and self.gap:
            return self.n - 1, self.n - 1
        if not proof.proved or not proof.start <= alpha <= 1:
            raise ValueError("No simultaneous proof at this weight")
        if alpha >= proof.stop:
            return 0, 0

        def search(upper):
            lo, hi = 0, self.n - proof.hidden + 1
            while hi - lo > 1:
                k = (lo + hi) // 2
                a, b, e = self.values(k, proof)
                if ((1 - alpha) * b + alpha * e if upper else (1 - alpha) * a) > 1:
                    lo = k
                else:
                    hi = k
            return lo

        return search(False), search(True)
