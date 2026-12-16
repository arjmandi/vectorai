"""Column generation for one-message service plans, with exact pricing."""

from dataclasses import dataclass
from fractions import Fraction

from .channel import SCALE
from .channel_polish import optimize
from .menu_bound import Problem, require
from .menu_search import solve
from .signal_game import (
    ALPHABET,
    Code,
    budget,
    contributions,
    dot,
    evaluate,
    integers,
    main_decoders,
    oracle,
)


@dataclass(frozen=True)
class Fit:
    laws: list
    prices: list
    rounds: int
    columns: int
    pivots: int

    def diagnostics(self):
        return dict(rounds=self.rounds, columns=self.columns, pivots=self.pivots)


def constant(group, channel, label):
    return Code((label,) * channel.size, (label,) * len(group.rows))


def initialize(partition, channel, warm=None, fixed=None):
    columns = []
    for i, group in enumerate(partition):
        if fixed is None:
            # Put the always-eight, feasible reader first.
            choices = [constant(group, channel, v) for v in reversed(ALPHABET)]
        else:
            choices = [Code(fixed[i], (v,) * len(group.rows)) for v in sorted(set(fixed[i]))]
        if warm:
            choices.extend(c for c in warm[i] if fixed is None or c.labels == fixed[i])
        columns.append({contributions(group, channel, c): c for c in choices})
    return columns


def exact(problem, unit):
    cert, w, p = solve(problem, 0, unit)
    if cert.exact:
        return cert, w, p, 0
    return optimize(problem, w)


def generate(partition, channel, denom, warm=None, fixed=None, phase=False, penalty=32, limit=250):
    """Fixed-decoder trials add a temporary fallback. Remove it before any feasible claim."""
    menus = initialize(partition, channel, warm, fixed)
    limits = budget(denom, channel)
    unit = channel.unit * SCALE
    pivots = 0
    for step in range(1, limit + 1):
        book = []
        options = []
        for group, menu in zip(partition, menus, strict=True):
            rows = list(menu)
            choices = list(menu.values())
            if fixed is not None:
                if phase:
                    rows = [(0, *v[1:]) for v in rows]
                rows.insert(0, (unit * group.mass * (1 if phase else penalty), 0, 0, 0, 0))
                choices.insert(0, None)
            book.append(rows)
            options.append(choices)
        problem = Problem(book, limits)
        res, w, prices, it = exact(problem, unit)
        pivots += it
        b = integers(prices)
        weights = (0, *b[1:]) if phase else b
        n = 0
        for i, (group, menu) in enumerate(zip(partition, menus, strict=True)):
            best, code = oracle(group, channel, weights, None if fixed is None else fixed[i])
            if best < min(dot(row, b) for row in book[i]):
                v = contributions(group, channel, code)
                require(v not in menu, "Duplicate improving code")
                menu[v] = code
                n += 1
        if n == 0:
            # The restricted optimum is certified. No omitted code has lower price.
            require(res.exact, "Imprecise optimum")
            policies = []
            for g, mixture in enumerate(w):
                policies.append({options[g][a]: t for a, t in mixture.items()})
            return Fit(policies, prices, step, sum(map(len, book)), pivots)
    raise ArithmeticError("Iteration limit reached")


def fit(partition, channel, denom, warm=None):
    result = generate(partition, channel, denom, warm)
    info, bounds = evaluate(partition, channel, denom, result.laws, result.prices)
    if not info["exact"]:
        raise ArithmeticError("Missing pricing column")
    return result, info, bounds


def impossible(partition, channel, denom, fixed, prices):
    """Check a separating hyperplane with zero charge for work."""
    require(len(fixed) == len(partition), "Wrong decoder list")
    p = integers(prices)
    weights = (0, *p[1:])
    spent = sum(
        oracle(group, channel, weights, f)[0] for group, f in zip(partition, fixed, strict=True)
    )
    limit = dot(budget(denom, channel), p[1:])
    return Fraction(spent - limit, p[0] * channel.unit * SCALE * denom[0])


def static(partition, channel, denom, shared):
    fixed = main_decoders(shared.laws)
    if all(all(c.labels == f for c in w) for w, f in zip(shared.laws, fixed, strict=True)):
        return Fit(shared.laws, shared.prices, 0, 0, 0), False
    warm = shared.laws
    for fee in (64, 4096, 1048576):
        result = generate(partition, channel, denom, warm, fixed, penalty=fee)
        if all(None not in p for p in result.laws):
            row, bounds = evaluate(partition, channel, denom, result.laws, result.prices, fixed)
            require(row["exact"], "Missing static column")
            return result, False
        if impossible(partition, channel, denom, fixed, result.prices) > 0:
            return result, True
        warm = [{c: x for c, x in group.items() if c is not None} for group in result.laws]
    phase = generate(partition, channel, denom, warm, fixed, phase=True)
    require(
        impossible(partition, channel, denom, fixed, phase.prices) > 0,
        "The penalty continuation did not find a static optimum",
    )
    return phase, True
