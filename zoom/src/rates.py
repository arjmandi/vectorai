"""Two linear-size fields serving every uniform price of a collection of quotations.

The exact reference needs no third-party dependencies. Scores alternate opening
and closing. A pair of adjacent cancellations changes the answer by one fragment.
"""

import math
from dataclasses import dataclass
from fractions import Fraction


def exact(x):
    if isinstance(x, int | Fraction):
        return x
    a = float(x)
    if not math.isfinite(a):
        raise ValueError("A score or price must be finite")
    return Fraction(a)


def endpoints(intervals):
    return tuple(e for a, b in intervals for e in (2 * a, 2 * b - 1))


def spans(active):
    """Intervals have a start index and an exclusive stop, both in words."""
    out = []
    left = None
    prev = -1
    for j in active:
        if j <= prev or j % 2 != int(left is not None):
            raise ValueError("Expected increasing paired events")
        prev = j
        if left is None:
            left = j // 2
        else:
            out.append((left, j // 2 + 1))
            left = None
    if left is not None:
        raise ValueError("Unclosed quotation")
    return tuple(out)


def direct(weights, price):
    """Exact arithmetic two-state maximum recursion with persistent paths."""
    if len(weights) % 2:
        raise ValueError("Missing closing event")
    p = exact(price)
    bottom = (0, None)
    middle = None
    for j, value in enumerate(weights):
        x = exact(value)
        if j % 2:
            if middle[0] + x > bottom[0]:
                bottom = (middle[0] + x, (j, middle[1]))
        elif middle is None or bottom[0] + x - p > middle[0]:
            middle = (bottom[0] + x - p, (j, bottom[1]))
    result, node = bottom
    path = []
    while node:
        j, node = node
        path.append(j)
    return result, spans(reversed(path))


@dataclass(frozen=True)
class Field:
    thresholds: tuple
    partner: tuple
    protected: tuple

    def choose(self, price):
        p = exact(price)
        return spans(j for j, x in enumerate(self.thresholds) if x > p)

    def shown(self, price):
        p = exact(price)
        return tuple(j for j, x in enumerate(self.protected) if x is not None and x > p)

    def value(self, price):
        p = exact(price)
        return sum(x - p for j, x in enumerate(self.thresholds) if x > p and self.partner[j] > j)


def retain(rates, mate):
    """Compute each word's first appearance, taking care of simultaneous ties."""
    if len(rates) != len(mate) or len(mate) % 2:
        raise ValueError("Check rates and partners")
    result = []
    top = None
    outer = []
    for j, (level, k) in enumerate(zip(rates, mate, strict=True)):
        if not (0 <= k < len(mate) and mate[k] == j and rates[k] == level and (k - j) % 2):
            raise ValueError("Invalid activation pair")
        if j < k:
            if outer and (k >= outer[-1][0] or level > rates[outer[-1][0]]):
                raise ValueError("Crossing or out-of-order prices")
            outer.append((k, top))
            if top and level == top[0]:
                top = top[2]
            else:
                top = (level, top[1] if top else level, top)
        else:
            if not outer or outer[-1][0] != j:
                raise ValueError("Incompatible restoration")
            _, top = outer.pop()
        if j % 2 == 0:
            result.append(None if top is None else top[1])
    return tuple(result)


def compile_field(weights):
    """For any real price, strict thresholding gives the canonical maximum."""
    raw = tuple(exact(v) for v in weights)
    if len(raw) % 2:
        raise ValueError("Odd event count")
    q = []
    mate = [None] * len(raw)
    rates = [None] * len(raw)

    def cancel():
        j = q.pop()
        i = q.pop()
        rates[j] = rates[i] = raw[i] + raw[j]
        mate[j], mate[i] = i, j

    for j, x in enumerate(raw):
        while len(q) >= 2 and raw[q[-2]] < x:
            cancel()
        q.append(j)
    while q:
        cancel()
    return Field(tuple(rates), tuple(mate), retain(rates, mate))
