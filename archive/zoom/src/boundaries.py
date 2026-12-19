"""Verify nested top sets at unknown future depths with reusable weighted witness charges.

The guarantee covers a scoring rule with independent intervals, fixed positive integer
prices and ties resolved by ascending address. The full-score comparator lives separately.
"""

import math
from dataclasses import dataclass
from operator import index


def _inputs(low, high, cost):
    lo, h = tuple(map(float, low)), tuple(map(float, high))
    c = tuple(map(index, cost))
    if not len(lo) == len(h) == len(c) or not c or min(c) <= 0:
        raise ValueError("Expected one positive integer cost per score interval")
    if any(
        not (math.isfinite(a) and math.isfinite(b) and a <= b) for a, b in zip(lo, h, strict=True)
    ):
        raise ValueError("Invalid closed intervals")
    return lo, h, c


def depth(k, n):
    if type(k) is bool or not 0 <= index(k) <= n:
        raise ValueError("Invalid top count")
    return int(k)


def observed(values, i, x):
    z = float(x)
    if not values[0][i] <= z <= values[1][i]:
        raise ValueError("Observation outside certified interval")
    return z


def order(x):
    return sorted(range(len(x)), key=lambda j: (-x[j], j))


def boundary(low, high, k):
    """Smallest guaranteed score among k lower leaders and largest outer upper bound."""
    row = order(low)
    if not 0 < k < len(row):
        return row[:k], None
    a = row[k - 1]
    b = max(row[k:], key=lambda i: (high[i], -i))
    if (low[a], -a) > (high[b], -b):
        return row[:k], None
    return row[:k], tuple(i for i in (a, b) if low[i] < high[i])


@dataclass(frozen=True)
class Decision:
    depth: int
    members: tuple
    reads: int
    paid: int
    dual: int


class Ledger:
    """No unrevealed value is accessible to this object. Inspections can be batched externally."""

    def __init__(self, low, high, cost, method="dual"):
        lo, h, self.cost = _inputs(low, high, cost)
        self.low = list(lo)
        self.high = list(h)
        self.left = list(self.cost)
        self.n = len(lo)
        if method not in ("dual", "dual_outer", "inside", "outside", "upper", "wide", "cheap"):
            raise ValueError("Unknown selector")
        self.method = method
        self.pending = None
        self.opened = []
        self.paid = 0
        self.dual = 0
        self.receipts = []
        self.decisions = {}

    def request(self, k):
        """Return the next address or a decision. A repeated request never incurs a new charge."""
        k = depth(k, self.n)
        if self.pending is not None:
            if self.pending[0] != k:
                raise ValueError("Finish the pending inspection first")
            return self.pending[1]
        if k in self.decisions:
            return Decision(k, self.decisions[k], len(self.opened), self.paid, self.dual)
        leaders, witness = boundary(self.low, self.high, k)
        if witness is None:
            members = tuple(sorted(leaders))
            self.decisions[k] = members
            return Decision(k, members, len(self.opened), self.paid, self.dual)
        assert witness
        charge = 0
        if self.method in ("dual", "dual_outer"):
            charge = min(self.left[i] for i in witness)
            options = [i for i in witness if self.left[i] == charge]
            chosen = options[0 if self.method == "dual" else -1]
        elif self.method == "upper":
            known = [j for j in range(self.n) if self.low[j] < self.high[j]]
            chosen = max(known, key=lambda j: (self.high[j], -j))
        elif self.method == "inside":
            chosen = witness[0]
        elif self.method == "outside":
            chosen = witness[-1]
        elif self.method == "wide":
            chosen = max(witness, key=lambda i: (self.high[i] - self.low[i]) / self.cost[i])
        else:
            chosen = min(witness, key=self.cost.__getitem__)
        self.pending = (k, chosen, witness, charge)
        return chosen

    def reveal(self, i, x):
        if self.pending is None or self.pending[1] != i:
            raise ValueError("Supply the requested address")
        k, addr, witness, charge = self.pending
        x = observed((self.low, self.high), addr, x)
        self.pending = None
        for j in witness:
            self.left[j] -= charge
        self.dual += charge
        self.opened.append(addr)
        self.receipts.append((k, addr, witness, charge))
        self.low[addr] = self.high[addr] = x
        self.paid += self.cost[addr]
        if self.method in ("dual", "dual_outer"):
            assert self.left[addr] == 0 and self.paid <= 2 * self.dual

    def view(self, k, reader):
        while True:
            d = self.request(k)
            if isinstance(d, Decision):
                return d
            self.reveal(d, reader(d))


def _cover(cost, bands, edges):
    """Integral maximum flow and a minimum weighted cover of the remaining bipartite graph."""
    n = len(cost)
    a, b = n, n + 1
    capacity = [{} for _ in range(n + 2)]

    def arc(x, y, c):
        capacity[x][y] = c
        capacity[y][x] = 0

    limit = 1 + sum(cost)
    odd = set()
    even = set()
    for i, j in edges:
        assert abs(bands[i] - bands[j]) == 1
        if bands[i] % 2:
            i, j = j, i
        even.add(i)
        odd.add(j)
        arc(i, j, limit)
    for i in even:
        arc(a, i, cost[i])
    for j in odd:
        arc(j, b, cost[j])
    value = 0
    while True:
        parent = {a: None}
        todo = [a]
        for x in todo:
            for y, c in capacity[x].items():
                if c > 0 and y not in parent:
                    parent[y] = x
                    todo.append(y)
            if b in parent:
                break
        if b not in parent:
            answer = (even - set(todo)) | (odd & set(todo))
            assert sum(cost[i] for i in answer) == value
            assert all(i in answer or j in answer for i, j in edges)
            return answer
        end = b
        flow = limit
        while end != a:
            x = parent[end]
            flow = min(flow, capacity[x][end])
            end = x
        end = b
        while end != a:
            x = parent[end]
            capacity[x][end] -= flow
            capacity[end][x] += flow
            end = x
        value += flow


def minimum(low, high, cost, truth, requests):
    """Hindsight cheapest joint certificate. Never supplied to the online rule."""
    lo, h, c = _inputs(low, high, cost)
    n = len(lo)
    if len(truth) != n:
        raise ValueError("Incorrect number of observations")
    s = [observed((lo, h), i, x) for i, x in enumerate(truth)]
    cuts = {depth(k, n) for k in requests}
    perm = order(s)
    groups = []
    bands = [None] * n
    for pos, i in enumerate(perm):
        if pos == 0 or pos in cuts:
            groups.append([])
        groups[-1].append(i)
        bands[i] = len(groups) - 1
    needed = set()
    edges = []
    # Only neighboring boundaries are relevant. Strict separation propagates by transitivity.
    for left, right in zip(groups, groups[1:], strict=False):
        for i in left:
            for j in right:
                if (lo[i], -i) < (s[j], -j):
                    needed.add(i)
                if (s[i], -i) < (h[j], -j):
                    needed.add(j)
                if (lo[i], -i) < (h[j], -j):
                    edges.append((i, j))
    unresolved = [(i, j) for i, j in edges if i not in needed and j not in needed]
    needed |= _cover(c, bands, unresolved)
    u = [s[i] if i in needed else lo[i] for i in range(n)]
    v = [s[i] if i in needed else h[i] for i in range(n)]
    for k in cuts:
        members, wit = boundary(u, v, k)
        assert wit is None and set(members) == set(perm[:k])
    return sum(c[i] for i in needed), tuple(sorted(needed))
