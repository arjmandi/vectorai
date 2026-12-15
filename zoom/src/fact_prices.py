"""Training-only prices for switching individual property readers."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from .fact_offer import charge, cost, objective, subsets

METHODS = ("confidence", "mass", "risk", "repairs", "gain", "joint")
BUDGETS = (1, 2, 5, 10, 25, 50)


def upper(rows):
    """Undominated vertices for max y-price*x, for nonnegative prices."""
    best = {}
    for x, y in rows:
        if not (x >= 0 and isfinite(y) and isfinite(x)):
            raise ValueError("Invalid point")
        best[x] = max(y, best.get(x, y))
    chain = []
    for x, y in sorted(best.items()):
        if chain and y <= chain[-1][1]:
            continue
        while len(chain) > 1:
            a, b = chain[-2]
            c, d = chain[-1]
            if (d - b) * (x - c) > (y - d) * (c - a):
                break
            chain.pop()
        chain.append((x, y))
    return chain


def jumps(tickets, method):
    """Decreasing-price breakpoints and positive increments of the real token bill."""
    if method not in METHODS:
        raise ValueError("Unknown selector")
    if any(t.price <= 0 for t in tickets):
        raise ValueError("Nonpositive token price")
    if method != "joint":
        for t in tickets:
            if not t.known:
                u = objective((t,), 1, method)
                if u > 0:
                    yield u if method == "confidence" else u / t.price, t.price
        return
    hull = upper((cost(tickets, s), objective(tickets, s, method)) for s in subsets(tickets))
    for (a, b), (c, d) in zip(hull, hull[1:], strict=False):
        yield ((d - b) / (c - a), c - a)


@dataclass(frozen=True)
class Level:
    pct: int
    fee: float
    estimated: int
    tokens: int
    calls: int
    possible: int


def schedule(groups, method, budgets=BUDGETS):
    """Buy all positive-value transitions up to each training allowance. Never split a tie."""
    if not groups or method not in METHODS or not all(0 <= p <= 100 for p in budgets):
        raise ValueError("Check population, policy and landmarks")
    full = sum(t.price for g in groups for t in g if not t.known)
    delta = defaultdict(int)
    for group in groups:
        for slope, step in jumps(group, method):
            if not slope > 0 or not isfinite(slope):
                raise ArithmeticError("Invalid transition")
            delta[slope] += step
    slopes = sorted(delta, reverse=True)
    levels = []
    for pct in budgets:
        target = full * pct // 100
        planned = 0
        fee = 0.0
        for i, slope in enumerate(slopes):
            if planned + delta[slope] > target:
                fee = (slopes[i - 1] + slope) * 0.5 if i else slope * 2
                break
            planned += delta[slope]
        # Verify the actual rule, including floating point and ties in predicted utilities.
        while True:
            actions = [charge(group, method, fee) for group in groups]
            spent = sum(cost(g, s) for g, s in zip(groups, actions, strict=True))
            if spent <= target:
                break
            if not slopes:
                raise ArithmeticError("Unexpected overspend")
            i = next((k for k, s in enumerate(slopes) if s <= fee), len(slopes))
            higher = (slopes[i - 1] + slopes[i - 2]) * 0.5 if i >= 2 else 2 * slopes[0]
            if not higher > fee:
                higher = 2 * fee
            if not isfinite(higher) or fee > 2:
                raise ArithmeticError("Inconsistent purchasing rule")
            fee = higher
        levels.append(Level(pct, fee, planned, spent, sum(s.bit_count() for s in actions), full))
    return levels


def fixed(tickets, two, four):
    """A fixed subset per nominated arity, skipping previously bound observations."""
    if len(tickets) not in (2, 4) or not (0 <= two < 4 and 0 <= four < 16):
        raise ValueError("Check arity and fixed positions")
    return (two if len(tickets) == 2 else four) & subsets(tickets)[-1]
