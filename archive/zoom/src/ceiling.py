"""Small exact model of a single hidden source, optional replies and result-dependent costs.

No fitting or access to saved articles. Use this rational implementation as a reference.
"""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import prod
from typing import NamedTuple

Q = Fraction
ZERO, ONE = Q(0), Q(1)
STOP = -1


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rational(v):
    check(type(v) in (int, Q) and v >= 0, "Need a nonnegative rational")
    return Q(v)


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def masks(mask):
    j = mask
    while j:
        yield j
        j = (j - 1) & mask
    yield 0


class Event(NamedTuple):
    null: Q
    hit: Q
    old: Q
    new: Q


@dataclass(frozen=True)
class Site:
    prior: Q
    fee: Q
    events: tuple[Event, ...]

    def __post_init__(self):
        check(0 < rational(self.prior) <= 1 and rational(self.fee) > 0, "Mass or cost")
        check(
            bool(self.events)
            and all(
                isinstance(t, Event) and all(rational(x) >= 0 for x in t) and t.null > 0
                for t in self.events
            ),
            "Invalid event",
        )
        check(
            sum(t.null for t in self.events) == sum(t.hit for t in self.events) == 1,
            "Bad distribution",
        )

    @property
    def before(self):
        return sum(t.hit * t.old for t in self.events)

    @property
    def law(self):
        return tuple(
            (Q(t.null), Q(self.prior * t.hit, t.null) * max(t.old, t.new)) for t in self.events
        )

    @property
    def delta(self):
        return tuple(self.prior * (Q(t.hit, t.null) - ONE) for t in self.events)


@dataclass(frozen=True)
class Decision:
    value: Q
    optimal: tuple

    @classmethod
    def best(cls, options):
        value = max(options.values())
        return cls(value, tuple(j for j, v in options.items() if v == value))


def bayes(sites, price):
    """Solve with the actual posterior, normalized after every answer. No transformed values."""
    check(bool(sites) and sum(s.prior for s in sites) <= 1, "Priors")
    price = rational(price)
    p = tuple(Q(s.prior) for s in sites)
    prior = p + (1 - sum(p),)

    # Index i=len(sites) is the outside event.
    @cache
    def solve(history, masses):
        stop = ZERO
        for i, s in enumerate(sites):
            j = history[i]
            u = s.before if j < 0 else max(s.events[j].old, s.events[j].new)
            stop = max(stop, masses[i] * u)
        options = {STOP: stop}
        for i, s in enumerate(sites):
            if history[i] >= 0:
                continue
            v = -s.fee * price
            for j, t in enumerate(s.events):
                child = tuple(m * (t.hit if h == i else t.null) for h, m in enumerate(masses))
                z = sum(child)
                if z > 0:
                    nxt = (*history[:i], j, *history[i + 1 :])
                    v += z * solve(nxt, tuple(m / z for m in child)).value
            options[i] = v
        return Decision.best(options)

    return solve((-1,) * len(sites), prior)


def bellman(sites, price, snapshot=None):
    """Use only the mask, normalizer and strongest paid numerator. Include ties."""
    check(bool(sites) and sum(s.prior for s in sites) <= 1, "Priors")
    price = rational(price)
    a = [s.before * s.prior for s in sites]
    obs = [tuple(zip(s.law, s.delta, strict=True)) for s in sites]

    @cache
    def solve(rest, z, b):
        left = tuple(bits(rest))
        options = {STOP: max([b] + [a[i] for i in left])}
        for i in left:
            child = rest ^ (1 << i)
            options[i] = -price * sites[i].fee * z + sum(
                q * solve(child, z + d, max(b, y)).value for (q, y), d in obs[i]
            )
        return Decision.best(options)

    if snapshot is None:
        snapshot = ((1 << len(sites)) - 1, ONE, ZERO)
    r, z, b = snapshot
    check(
        0 <= r < 1 << len(sites) and z >= sum(-min(sites[i].delta) for i in bits(r)), "Invalid mass"
    )
    return solve(r, rational(z), rational(b))


def excess(law, t):
    return sum((q * max(ZERO, y - t) for q, y in law), ZERO)


def root(law, charge):
    """Invert the sum of expected positive parts. Input masses need not sum to one."""
    order = sorted(law, key=lambda pair: pair[1], reverse=True)
    check(bool(order) and ZERO <= charge <= excess(order, ZERO), "Infeasible charge")
    m = s = ZERO
    for j, (q, y) in enumerate(order):
        m += q
        s += q * y
        t = Q(s - charge, m)
        after = order[j + 1][1] if j + 1 < len(order) else 0
        if t >= after:
            check(t <= y, "High threshold")
            return t
    raise ArithmeticError("Unreachable slope")


def expectation(laws, b):
    """Direct expectation by the ascending finite knots of the survival integral."""
    points = sorted({y for law in laws for _, y in law if y > b})
    last = b
    result = b
    for t in points:
        result += (t - last) * (ONE - prod(sum(q for q, y in law if y < t) for law in laws))
        last = t
    return result


def imposed(laws, prices, b):
    """Independent-cost oracle by direct optimization. B is a permanent outside option."""

    @cache
    def rec(mask, value):
        options = [value]
        for i in bits(mask):
            after = mask ^ (1 << i)
            options.append(-prices[i] + sum(q * rec(after, max(value, y)) for q, y in laws[i]))
        return max(options)

    return rec((1 << len(laws)) - 1, b)


@dataclass(frozen=True)
class Costs:
    laws: tuple
    fees: tuple
    drops: tuple
    z: Q
    price: Q
    floor: Q

    @classmethod
    def initial(cls, sites, price, b=ZERO, z=ONE):
        return cls(
            tuple(s.law for s in sites),
            tuple(s.fee for s in sites),
            tuple(-min(s.delta) for s in sites),
            Q(z),
            rational(price),
            max([rational(b)] + [s.before * s.prior for s in sites]),
        )

    def __post_init__(self):
        check(0 < len(self.laws) == len(self.fees) == len(self.drops) <= 16, "Small problems only")
        check(
            all(rational(f) > 0 for f in self.fees)
            and sum(map(rational, self.drops)) <= rational(self.z),
            "Invalid payments",
        )
        rational(self.floor)
        rational(self.price)
        for law in self.laws:
            check(
                sum(u for u, _ in law) == 1
                and all(rational(p) > 0 and rational(y) >= 0 for p, y in law),
                "Invalid null rule",
            )

    @property
    def all(self):
        return (1 << len(self.laws)) - 1

    def prices(self):
        # Use the ordered definition, independent of the pair expansion.
        order = sorted(
            range(len(self.laws)), key=lambda i: Q(self.drops[i], self.fees[i]), reverse=True
        )
        a = [ZERO]
        for mask in range(1, self.all + 1):
            z, cost = self.z, ZERO
            for i in order:
                if mask & (1 << i):
                    cost += z * self.fees[i]
                    z -= self.drops[i]
            a.append(cost * self.price)
        return a


def subset_sums(items):
    values = [ZERO]
    for v in items:
        values += [x + v for x in values]
    return values


def violation(available, frozen, fees, items):
    """Largest maximizer, via the union of ties in the supermodular excess."""
    sums = subset_sums(items)

    def score(a):
        return sums[a] - fees[a | frozen] + fees[frozen]

    best = 0
    winner = 0
    for subset in masks(available):
        gap = score(subset)
        if gap > best:
            best = gap
            winner = subset
        elif gap == best:
            winner |= subset
    check(score(winner) == best, "Maximizers are not closed under union")
    return best, winner


@dataclass(frozen=True)
class Certificate:
    prices: tuple
    limits: tuple

    def verify(self, case):
        n = len(case.laws)
        check(n == len(self.limits) == len(self.prices), "Wrong table")
        check(
            all(
                rational(x) == excess(law, rational(t))
                for x, law, t in zip(self.prices, case.laws, self.limits, strict=True)
            ),
            "Wrong excess",
        )
        k = subset_sums(self.prices)
        weights = [ZERO] * (1 << n)
        for mask in range(1, case.all + 1):
            items = list(bits(mask))
            value = case.z * sum(case.fees[j] for j in items)
            value -= sum(
                max(case.fees[j] * case.drops[k], case.fees[k] * case.drops[j])
                for j in items
                for k in items
                if j < k
            )
            weights[mask] = value * case.price
            check(k[mask] <= weights[mask], "Excess total charge")
        for t in set(self.limits) - {ZERO}:
            mask = sum(1 << j for j, v in enumerate(self.limits) if v >= t)
            check(k[mask] == weights[mask], "Loose cap prefix")
        return self

    def clip(self, case):
        return tuple(
            tuple((q, min(y, t)) for q, y in law)
            for t, law in zip(self.limits, case.laws, strict=True)
        )


def certify(case):
    """Split at a tight set, with at most 2n−1 calls after initial selection."""
    fees = case.prices()
    a = case.laws
    caps = [ZERO] * len(a)

    def divide(before, free):
        if not free:
            return
        atoms = [pair for i in bits(free) for pair in a[i]]
        cost = fees[before | free] - fees[before]
        t = root(atoms, cost)
        v, inside = violation(free, before, fees, [excess(law, t) for law in a])
        if v > 0:
            check(inside != 0 and inside != free, "No smaller parts")
            divide(before, inside)
            divide(before | inside, free ^ inside)
        else:
            for i in bits(free):
                caps[i] = t

    limits = [excess(law, ZERO) for law in a]
    _, first = violation(case.all, 0, fees, limits)
    divide(0, first)
    x = tuple(excess(law, t) for law, t in zip(a, caps, strict=True))
    return Certificate(x, tuple(caps)).verify(case)


def grid_law(laws, floor):
    """Compressed field of slopes, with coordinates in cumulative excess."""
    points = sorted({y for law in laws for _, y in law if y > floor})
    ratio = []
    totals = []
    u = ZERO
    last = floor
    for t in points:
        survival = [sum(p for p, y in law if y >= t) for law in laws]
        H = sum(survival)
        K = ONE - prod(ONE - s for s in survival)
        u += (t - last) * H
        totals.append(u)
        ratio.append(Q(K, H))
        last = t
    check(ratio == sorted(ratio), "Resolution reversal")
    return tuple(totals), tuple(ratio)


def bounds(steps, table):
    check(type(steps) is int and steps >= 1, "Invalid mesh")
    knots, values = table
    if not knots:
        return ZERO, ZERO
    price = knots[-1] / steps
    seq = [values[0]]
    seq.extend(values[bisect_right(knots, price * j)] for j in range(1, steps))
    seq.append(values[-1])
    return price * sum(seq[:-1]), price * sum(seq[1:])


def measures(case, witness):
    capped = witness.verify(case).clip(case)
    x = [excess(law, case.floor) for law in case.laws]
    d, mask = violation(case.all, 0, case.prices(), x)
    check(sum(excess(law, case.floor) for law in capped) == d, "Integral mismatch")
    naive = []
    fixed = case.z - sum(case.drops)
    for i, law in enumerate(case.laws):
        minimum = case.price * case.fees[i] * (fixed + case.drops[i])
        t = root(law, min(minimum, excess(law, ZERO)))
        naive.append(tuple((p, min(y, t)) for p, y in law))
    base = case.floor
    upper = expectation(capped, base)
    check(base <= upper <= min(base + d, expectation(naive, base)), "Wrong upper interval")
    return dict(
        stop=base,
        charged=upper,
        independent=expectation(naive, base),
        free=expectation(case.laws, base),
        separate=base + d,
        size=mask.bit_count(),
    )
