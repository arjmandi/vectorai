"""One fixed-length message and five graded decisions. Uses only the standard library."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from math import lcm

from .channel import COST, NAMES, SCALE, TARGETS, VIEWS, coefficients
from .menu_bound import Problem, encode, ratio, require

SIZE = len(COST)
ALPHABET = tuple(range(SIZE))
PER = 1000
BASE = (1, 5, 10, 20, 50, 100, 200, 300, 400, 500)
ERRORS = {2: BASE, 4: (*BASE, 600, 700, 750)}


@dataclass(frozen=True)
class Group:
    label: int
    mass: int
    # All losses are multiplied by class multiplicities, including full passage counts.
    rows: tuple
    totals: tuple


def sum_rows(rows):
    return tuple(map(sum, zip(*rows, strict=True)))


def groups(cases, view):
    result = []
    for label, seq in groupby(coefficients(cases, view), lambda r: r[0]):
        classes = list(seq)
        matrices = tuple(tuple(tuple(v * n for v in x) for x in t) for _, n, t in classes)
        totals = tuple(sum_rows(u) for u in zip(*matrices, strict=True))
        result.append(Group(label, sum(n for _, n, _ in classes), matrices, totals))
    return tuple(result)


@dataclass(frozen=True)
class Channel:
    size: int
    errors: int

    def __post_init__(self):
        require(type(self.size) is int and 1 <= self.size <= SIZE, "Unknown alphabet")
        require(
            type(self.errors) is int and 0 <= self.errors * self.size <= (self.size - 1) * PER,
            "Invalid symmetric noise",
        )

    @property
    def unit(self):
        return max(1, (self.size - 1) * PER)

    @property
    def signal(self):
        return self.unit - self.size * self.errors


@dataclass(frozen=True)
class Code:
    """A sorted label per symbol and the intended label per decision type."""

    labels: tuple
    send: tuple

    def validate(self, group, channel):
        require(
            len(self.labels) == channel.size
            and all(type(s) is int and s in ALPHABET for s in self.labels)
            and self.labels == tuple(sorted(self.labels)),
            "Bad decoder",
        )
        require(
            len(self.send) == len(group.rows)
            and all(type(s) is int and s in self.labels for s in self.send),
            "Bad encoder",
        )

    def pack(self):
        return ["".join(map(str, x)) for x in (self.labels, self.send)]

    @classmethod
    def parse(cls, pair):
        require(
            type(pair) is list
            and len(pair) == 2
            and all(type(s) is str and s.isascii() and s.isdigit() for s in pair),
            "Bad coding strings",
        )
        return cls(*[tuple(map(int, s)) for s in pair])


def contributions(group, channel, code):
    code.validate(group, channel)
    intended = sum_rows([r[u] for r, u in zip(group.rows, code.send, strict=True)])
    background = sum_rows([group.totals[u] for u in code.labels])
    return tuple(
        channel.signal * x + channel.errors * y for x, y in zip(intended, background, strict=True)
    )


def volume(group, channel, code):
    code.validate(group, channel)
    counts = Counter(code.labels)
    val = [counts[i] * group.mass * channel.errors for i in ALPHABET]
    for q, r in zip(code.send, group.rows, strict=True):
        val[q] += channel.signal * (r[1][0] // SCALE)
    return val


def integers(prices):
    require(
        len(prices) == len(TARGETS) and all(isinstance(p, Fraction) and p >= 0 for p in prices),
        "Need nonnegative rational prices",
    )
    d = lcm(*(p.denominator for p in prices))
    return (d, *(int(d * p) for p in prices))


def dot(v, p):
    return sum(x * y for x, y in zip(v, p, strict=True))


def lowest_sums(values):
    """Sum of per-class minima for every nonempty set, via the superset transform."""
    full = (1 << SIZE) - 1
    diffs = [0] * (full + 1)
    for row in values:
        order = sorted(ALPHABET, key=row.__getitem__, reverse=True)
        mask = 0
        for j in range(SIZE - 1):
            mask |= 1 << order[j]
            diffs[mask] += row[order[j]] - row[order[j + 1]]
        diffs[full] += row[order[-1]]
    for bit in (1 << j for j in ALPHABET):
        for v in range(full):
            if not v & bit:
                diffs[v] += diffs[v | bit]
    return diffs


def decoders(cost, channel):
    """Support set suffices. Extra symbols repeat the least expensive fixed label in it."""
    for mask in range(1, 1 << SIZE):
        if mask.bit_count() > channel.size:
            continue
        options = tuple(i for i in ALPHABET if mask & (1 << i))
        extra = min(options, key=cost.__getitem__)
        expanded = tuple(sorted(options + (extra,) * (channel.size - len(options))))
        yield mask, expanded


def oracle(group, channel, prices, decoder=None):
    """Minimum of integer priced total over all codes, including repeated labels."""
    values = [tuple(dot(action, prices) for action in row) for row in group.rows]
    totals = tuple(dot(action, prices) for action in group.totals)
    if decoder is None:
        sums = lowest_sums(values)
        best, labels = min(
            (channel.signal * sums[mask] + channel.errors * sum(totals[i] for i in labels), labels)
            for mask, labels in decoders(totals, channel)
        )
    else:
        labels = decoder
        best = channel.signal * sum(
            min(row[i] for i in labels) for row in values
        ) + channel.errors * sum(totals[i] for i in labels)
    out = Code(labels, tuple(min(labels, key=r.__getitem__) for r in values))
    require(dot(contributions(group, channel, out), prices) == best, "Incorrect minimum")
    return best, out


def budget(denom, channel):
    return tuple((d * SCALE // 100) * channel.unit for d in denom)


def restricted(partition, channel, denom, menus):
    return Problem(
        [[contributions(g, channel, c) for c in m] for g, m in zip(partition, menus, strict=True)],
        budget(denom, channel),
    )


def evaluate(partition, channel, denom, policies, prices, fixed=None):
    require(
        len(partition) == len(policies)
        and sum(g.mass for g in partition) == denom[0]
        and all(type(d) is int and d > 0 for d in denom),
        "Problem mismatch",
    )
    if fixed is not None:
        require(len(fixed) == len(partition), "Wrong fixed decoder list")
    value = integers(prices)
    limits = budget(denom, channel)
    lb = -dot(limits, value[1:])
    actual = [Fraction(0)] * 5
    shares = [Fraction(0)] * SIZE
    for j, (g, policy) in enumerate(zip(partition, policies, strict=True)):
        require(
            bool(policy)
            and all(isinstance(w, Fraction) and w > 0 for w in policy.values())
            and sum(policy.values()) == 1,
            "Invalid probability law",
        )
        decoder = None if fixed is None else fixed[j]
        for c, w in policy.items():
            require(decoder is None or c.labels == decoder, "Changed fixed decoder")
            amounts = contributions(g, channel, c)
            counts = volume(g, channel, c)
            for k, v in enumerate(amounts):
                actual[k] += v * w
            for k, v in enumerate(counts):
                shares[k] += v * w
        lb += oracle(g, channel, value, decoder)[0]
    unit = channel.unit * denom[0]
    require(sum(shares) == unit and dot(shares, COST) * SCALE == actual[0], "Bad action shares")
    require(all(v <= b for v, b in zip(actual[1:], limits, strict=True)), "Unmet limits")
    low = Fraction(lb, value[0] * SCALE * unit)
    high = actual[0] / (SCALE * unit)
    require(low <= high, "Crossed prices")
    results = dict(
        groups=len(partition),
        shared_mixes=sum(len({c.labels for c in m}) > 1 for m in policies),
        mixtures=sum(len(m) > 1 for m in policies),
        deployed=sum(len(m) for m in policies),
        exact=int(low == high),
        low=float(low),
        high=float(high),
        gap=float(high - low),
        **{a: float(x / unit) for a, x in zip(NAMES, shares, strict=True)},
        **{
            a: float(-x / (SCALE * channel.unit * d))
            for a, x, d in zip(TARGETS, actual[1:], denom, strict=True)
        },
        **{"price_" + a: float(x) for a, x in zip(TARGETS, prices, strict=True)},
    )
    return results, (low, high)


def pack(view, channel, policies, prices):
    return dict(
        view=view,
        size=channel.size,
        errors=channel.errors,
        laws=[[[c.pack(), encode(x)] for c, x in v.items()] for v in policies],
        prices=[encode(x) for x in prices],
    )


def unpack(entry):
    require(entry["view"] in VIEWS, "Unknown view")
    channel = Channel(entry["size"], entry["errors"])
    result = []
    for law in entry["laws"]:
        pool = {Code.parse(p): ratio(r) for p, r in law}
        require(len(pool) == len(law), "Duplicate schedule")
        result.append(pool)
    return channel, result, [ratio(p) for p in entry["prices"]]


def main_decoders(policies):
    return [min(p, key=lambda c: (-p[c], c.labels, c.send)).labels for p in policies]
