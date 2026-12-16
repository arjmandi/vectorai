"""Exact rational demonstration of the strip circuit with a finite rank reward.

Polynomials are indexed by (power of review probability, number above the
current height). Keeping zero coefficients preserves reverse paths on ties.
Small instances only. Dense asymptotic bounds use fast polynomial products.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from numbers import Rational


def rational(x):
    if not isinstance(x, Rational):
        raise TypeError("Use exact rational inputs")
    return Q(x)


@dataclass(frozen=True)
class Site:
    keep: Q
    skip: Q
    outcomes: tuple

    def __init__(self, keep, skip, outcomes):
        q, w = rational(keep), rational(skip)
        law = tuple((rational(x), rational(p)) for x, p in outcomes)
        if not (0 <= q <= 1 and w >= 0 and law and sum(p for x, p in law) == 1):
            raise ValueError("Check retention, prior and probability sum")
        if any(x < 0 or p < 0 for x, p in law):
            raise ValueError("Required nonnegative scores and masses")
        object.__setattr__(self, "keep", q)
        object.__setattr__(self, "skip", w)
        object.__setattr__(self, "outcomes", law)


@dataclass(frozen=True)
class Edge:
    index: int
    height: Q
    before: tuple
    after: tuple


def events(sites):
    result = []
    for i, site in enumerate(sites):
        # Endpoints give probabilities of not exceeding the height at t=0,1.
        q = site.keep
        a = b = 1 - q
        changes = [(site.skip, q, Q(0))] + [(x, Q(0), p * q) for x, p in site.outcomes]
        for x, da, db in sorted(changes):
            prev = a, b
            a += da
            b += db
            result.append(Edge(i, x, prev, (a, b)))
        if a != 1 or b != 1:
            raise ArithmeticError("Terminal probabilities changed")
    result.sort(key=lambda e: e.height)
    return result


class Circuit:
    """Straight-line additions and products with truncation in rank only."""

    def __init__(self, rank):
        self.rank = rank
        self.values = []
        self.backward = []

    def node(self, values, rule):
        self.values.append(values)
        self.backward.append(rule)
        return len(self.values) - 1

    def scalar(self, v):
        return self.node({(0, 0): v}, ("constant",))

    def factor(self, j, endpoints):
        a, b = endpoints
        diff = b - a
        x = {(0, 0): a, (1, 0): diff}
        if self.rank > 1:
            x.update({(0, 1): 1 - a, (1, 1): -diff})
        return self.node(x, ("change", j, diff))

    def add(self, left, right):
        x = self.values[left].copy()
        for k, v in self.values[right].items():
            x[k] = x.get(k, Q(0)) + v
        return self.node(x, ("sum", left, right))

    def pairs(self, left, right):
        for a, x in self.values[left].items():
            for b, y in self.values[right].items():
                r = a[1] + b[1]
                if r < self.rank:
                    yield a, x, b, y, (a[0] + b[0], r)

    def multiply(self, left, right):
        out = defaultdict(Q)
        for _, x, _, y, k in self.pairs(left, right):
            out[k] += x * y
        return self.node(dict(out), ("product", left, right))

    def attach(self, base, factors):
        if not factors:
            return base
        while len(factors) > 1:
            rest = [self.multiply(a, b) for a, b in zip(factors[::2], factors[1::2], strict=False)]
            if len(factors) % 2:
                rest.append(factors[-1])
            factors = rest
        return self.multiply(base, factors[0])

    def derivative(self, n, root, actions):
        adj = [defaultdict(Q) for _ in self.values]
        result = [Q(0)] * n
        adj[root].update(actions)
        for i in reversed(range(len(adj))):
            op, *args = self.backward[i]
            w = adj[i]
            if op == "sum":
                for j in args:
                    for m in self.values[j]:
                        adj[j][m] += w[m]
            elif op == "product":
                left, right = args
                for a, x, b, y, k in self.pairs(left, right):
                    adj[left][a] += w[k] * y
                    adj[right][b] += w[k] * x
            elif op == "change":
                index, diff = args
                result[index] += diff * (w[0, 0] - w[0, 1])
            elif op != "constant":
                raise ValueError("Unknown differentiation rule")
        return tuple(result)


def circuit(sites, rank):
    """Build the strip tree. Event j changes the state between leaves j-1 and j."""
    transitions = events(sites)
    m = len(transitions)
    edges = [None, *transitions]
    heights = [Q(0), *(e.height for e in transitions), transitions[-1].height]
    last = [0] * len(sites)
    prev = [0] * (m + 1)
    nxt = [m + 1] * (m + 1)
    for i in range(1, m + 1):
        site = edges[i].index
        prev[i] = last[site]
        if prev[i]:
            nxt[prev[i]] = i
        last[site] = i
    g = Circuit(rank)

    def build(start, r):
        if start + 1 == r:
            return g.scalar(heights[r] - heights[start])
        k = (start + r) // 2
        a, b = build(start, k), build(k, r)
        # First or last boundary of a missing site inside this node.
        left = [g.factor(edges[j].index, edges[j].before) for j in range(k, r) if prev[j] <= start]
        right = [
            g.factor(edges[j].index, edges[j].after) for j in range(start + 1, k + 1) if nxt[j] >= r
        ]
        return g.add(g.attach(a, left), g.attach(b, right))

    root = build(0, m + 1)
    return g, root, heights[-1]


@dataclass(frozen=True)
class Exact:
    opening: Q
    final: Q
    integral: Q
    prices: tuple
    polynomial: tuple
    nodes: int

    def at(self, x):
        t = rational(x)
        if not 0 <= t <= 1:
            raise ValueError("Invalid opening probability")
        return sum(a * t**j for j, a in enumerate(self.polynomial))


def integrate(sites, discount=(1,), lo=0, hi=1):
    """All marginal integrals over [lo,hi]. lo=hi returns a zero allocation."""
    n = len(sites)
    d = tuple(map(rational, discount))
    a, b = rational(lo), rational(hi)
    if not (n and 0 <= a <= b <= 1 and 0 < len(d) <= n):
        raise ValueError("Check rank and interval")
    if min(d) < 0 or any(x < y for x, y in zip(d, d[1:], strict=False)):
        raise ValueError("Rank discounts must be nonincreasing and nonnegative")
    g, root, high = circuit(sites, len(d))
    suffix = [sum(d[r:]) for r in range(len(d))]
    poly = [Q(0)] * (n + 1)
    poly[0] = high * suffix[0]
    actions = {}
    for (j, r), value in g.values[root].items():
        if j > n:
            raise ArithmeticError("A factor was counted twice")
        poly[j] -= suffix[r] * value
        actions[j, r] = -suffix[r] * (b ** (j + 1) - a ** (j + 1)) / (j + 1)
    prices = g.derivative(n, root, actions)
    result = Exact(
        sum(x * a**j for j, x in enumerate(poly)),
        sum(x * b**j for j, x in enumerate(poly)),
        sum(x * (b ** (j + 1) - a ** (j + 1)) / (j + 1) for j, x in enumerate(poly)),
        prices,
        tuple(poly),
        len(g.values),
    )
    if sum(prices) != result.final - result.opening:
        raise ArithmeticError("Lost a marginal contribution")
    return result
