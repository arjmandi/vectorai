"""Sharp, directed worst-case loss for multiset F1. No reference is an input."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Drop:
    value: Fraction
    length: int
    overlap: int


ZERO = Drop(Fraction(), 0, 0)


def f1(x, y):
    a = Counter(x)
    b = Counter(y)
    return Fraction(2 * (a & b).total(), a.total() + b.total()) if a and b else Fraction()


def endpoints(a, b, pairs):
    """Compare losses by cross multiplication and keep the first maximizing length."""
    best, den, n, shared = 0, 1, 0, 0
    for u, v in pairs:
        if not u:
            continue
        top = 2 * (u * (b + u) - v * (a + u))
        base = (a + u) * (b + u)
        if top * den > best * base:
            best, den, n, shared = top, base, u, v
    return Drop(Fraction(best, den), n, shared)


def interval(a, b, s):
    """Solve the relaxed three-count bound in logarithmic time, including ties."""
    if min(a, b, s) < 0 or not 0 <= a - s <= min(a, b):
        raise ValueError("Check old, new and lost counts")
    if a == 0:
        return ZERO
    # For u <= s the maximum is at s. For u >= s use the sign of the forward difference.
    # With a >= b the difference there is nonpositive. Otherwise the sign can change once.
    i, j = max(1, s), a
    if a <= b:
        while i < j:
            u = (i + j) // 2
            if a * (b + u) * (b + u + 1) > (b + s) * (a + u) * (a + u + 1):
                i = u + 1
            else:
                j = u
    return endpoints(a, b, [(i, i - s)])


def table(groups, witness=False):
    """Minimum repeated-token overlap by cardinality. Optional backtracking for tests."""
    h = [0]
    history = []
    for _, t, c in groups:
        if not 0 < c < t:
            raise ValueError("Expected a partially matched token")
        n = len(h) - 1
        new = []
        choices = []
        for u in range(n + t + 1):
            lo, hi = max(0, u - n), min(u, t)
            left = h[u - lo] + min(c, lo)
            right = h[u - hi] + min(c, hi)
            new.append(min(left, right))
            if witness:
                choices.append(lo if left <= right else hi)
        h = new
        if witness:
            history.append(choices)
    return h, history


def compute(old, new, witness=False):
    x, y = Counter(old), Counter(new)
    if any(type(t) is not int or t <= 0 for t in (*x.values(), *y.values())):
        raise ValueError("Expected strictly positive integer multiplicities")
    a, b = x.total(), y.total()
    c = (x & y).total()
    s = a - c
    relaxed = interval(a, b, s)
    mixed = [(token, t, y[token]) for token, t in x.items() if 0 < y[token] < t]
    lower = 1 - f1(x, y) if a else Fraction()
    upper = Fraction(2 * (a + b - 2 * c), 2 * (a + b) - 3 * c) if a else Fraction()
    if not mixed and not witness:
        return relaxed, relaxed, lower, upper, None
    absent = sum(t for token, t in x.items() if not y[token])
    h, history = table(mixed, witness)
    d = len(h) - 1

    def pairs():
        for u in range(absent, a + 1):
            use = min(d, u - absent)
            yield u, h[use] + u - absent - use

    result = endpoints(a, b, pairs())
    if not lower <= result.value <= relaxed.value <= upper <= 1:
        raise ArithmeticError("Inconsistent bounds")
    if not witness:
        return result, relaxed, lower, upper, None
    ref = Counter()
    left = result.length
    for token, count in x.items():
        if not y[token] and left:
            ref[token] = min(left, count)
            left -= ref[token]
    need = min(d, left)
    left -= need
    for (token, _, _), choices in zip(reversed(mixed), reversed(history), strict=True):
        taken = choices[need]
        if taken:
            ref[token] = taken
            need -= taken
    for token, count in x.items():
        if y[token] >= count and left:
            ref[token] = min(left, count)
            left -= ref[token]
    if left or need or not ref <= x or f1(x, ref) - f1(y, ref) != result.value:
        raise ArithmeticError("Invalid worst-case reference")
    return result, relaxed, lower, upper, ref


def loss(old, new):
    return compute(old, new)[0].value


def safe(history, proposed, risks, tolerance, *, adjacent=False):
    prior = history[-1:] if adjacent else history
    return all(risks[p, proposed] <= tolerance for p in prior)
