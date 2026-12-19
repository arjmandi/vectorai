"""A small rational revised simplex after eliminating the constraints for individual questions."""

from fractions import Fraction
from itertools import combinations
from math import lcm

from .menu_bound import SCALE, check
from .menu_search import solve, square


def columns(t, keys):
    """Eliminate one local probability per question. Keep zero-valued basic columns."""
    m, k = len(t.blocks), len(t.budget)
    anchor = [None] * m
    extra = {}
    for i, j in sorted(keys):
        if i == m:
            extra[i, j] = (0, *(SCALE * int(h == j) for h in range(k)))
        elif anchor[i] is None:
            anchor[i] = j
        else:
            extra[i, j] = tuple(
                x - y for x, y in zip(t.blocks[i][j], t.blocks[i][anchor[i]], strict=True)
            )
    if None in anchor or len(extra) != k:
        raise ArithmeticError("Incorrect number of anchors")
    return anchor, extra


def start(t, choices, slacks):
    m = len(t.blocks)
    positive = {(i, j): v for i, g in enumerate(choices) for j, v in g.items()}
    for h, s in enumerate(slacks):
        if s:
            positive[m, h] = s / SCALE
    spare = [(m, h) for h, v in enumerate(slacks) if not v]
    for extend in combinations(spare, m + len(slacks) - len(positive)):
        x = positive | dict.fromkeys(extend, Fraction(0))
        _, matrix = columns(t, x)
        if prices(matrix) is not None:
            return x
    raise ArithmeticError("Expected a basic feasible solution")


def prices(matrix):
    return square([v[1:] for v in matrix.values()], [-v[0] for v in matrix.values()])


def enter(t, anchor, p):
    """Bland's rule. Reduced costs use a common denominator for all active prices."""
    d = lcm(*(v.denominator for v in p))
    coeff = [d, *(int(v * d) for v in p)]
    for i, menu in enumerate(t.blocks):
        base = menu[anchor[i]]
        if len(menu) < 2:
            continue
        target = sum(v * w for v, w in zip(coeff, base, strict=True))
        for j, choice in enumerate(menu):
            if j != anchor[i] and sum(v * w for v, w in zip(coeff, choice, strict=True)) < target:
                return (i, j), tuple(x - y for x, y in zip(choice[1:], base[1:], strict=True))
    for j, v in enumerate(p):
        if v < 0:
            return (len(t.blocks), j), tuple(SCALE * int(j == r) for r in range(len(p)))
    return None


def improve(t, x, anchor, matrix, order):
    """Move along one feasible direction until a probability or slack reaches zero."""
    key, add = order
    if key in x:
        raise ArithmeticError("Basic column with strictly negative reduced cost")
    rows = list(zip(*(v[1:] for v in matrix.values()), strict=True))
    step = square(rows, [-v for v in add])
    if step is None:
        raise ArithmeticError("Singular basis")
    delta = {key: Fraction(1), **dict(zip(matrix, step, strict=True))}
    for (i, _), v in list(delta.items()):
        if i < len(anchor):
            h = i, anchor[i]
            delta[h] = delta.get(h, Fraction(0)) - v
    amount, remove = min((x[h] / (-v), h) for h, v in delta.items() if v < 0)
    x[key] = Fraction(0)
    for h, v in delta.items():
        x[h] += v * amount
    if x.pop(remove) != 0:
        raise ArithmeticError("Nonzero leaving variable")


def rational(t):
    old, plan, dual = solve(t)
    if old.exact:
        return old, plan, dual, 0
    slack = [b - a for a, b in zip(old.losses, t.budget, strict=True)]
    x = start(t, plan, slack)
    n = 0
    while True:
        anchor, matrix = columns(t, x)
        p = prices(matrix)
        attempt = enter(t, anchor, p)
        if attempt is None:
            result = [{} for _ in t.blocks]
            for (i, j), v in x.items():
                if i < len(result) and v:
                    result[i][j] = v
            cert = check(t, result, p)
            if not cert.exact or not old.low <= cert.high <= old.high:
                raise ArithmeticError("Disagreement on recomputation")
            return cert, result, p, n
        improve(t, x, anchor, matrix, attempt)
        n += 1
