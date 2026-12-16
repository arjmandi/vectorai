"""Small rational pivots after a floating point basis leaves a residual gap."""

from fractions import Fraction
from itertools import combinations
from math import lcm

from .menu_bound import check
from .menu_search import square


def column(task, base, element):
    i, j = element
    if i == len(base):
        return [0] + [int(j == h) for h in range(len(task.budget))]
    return [x - y for x, y in zip(task.blocks[i][j], task.blocks[i][base[i]], strict=True)]


def reduced(task, base, prices):
    # Bland's increasing order, with all slack variables last.
    scale = lcm(*(x.denominator for x in prices))
    integers = [scale, *(int(x * scale) for x in prices)]
    for i, group in enumerate(task.blocks):
        anchor = sum(x * y for x, y in zip(group[base[i]], integers, strict=True))
        for j, r in enumerate(group):
            if j != base[i] and sum(x * y for x, y in zip(r, integers, strict=True)) < anchor:
                return i, j
    for j, value in enumerate(prices):
        if value < 0:
            return len(base), j
    return None


def initial(task, weights):
    m = len(task.blocks)
    if len(weights) != m:
        raise ValueError("Check number of groups")
    k = len(task.budget)
    trial = check(task, weights, [Fraction(0)] * k)
    basis = {(i, j): p for i, w in enumerate(weights) for j, p in w.items()}
    for h, (b, s) in enumerate(zip(task.budget, trial.losses, strict=True)):
        if s < b:
            basis[m, h] = b - s
    base = [min(w) for w in weights]
    key = set(enumerate(base))
    extra = sorted(set(basis) - key)
    if len(extra) > k:
        raise ValueError("Need a basic feasible solution")
    for fill in combinations(
        [u for u in [(m, h) for h in range(k)] if u not in basis], k - len(extra)
    ):
        a = [column(task, base, item)[1:] for item in (*extra, *fill)]
        if square(a, [0] * k) is not None:
            basis.update({v: Fraction(0) for v in fill})
            return basis
    raise ArithmeticError("Dependent initial basis")


def optimize(task, weights, limit=10000):
    basis = initial(task, weights)
    m = len(task.blocks)
    for step in range(limit):
        base = [None] * m
        for i, j in basis:
            if i < m and (base[i] is None or j < base[i]):
                base[i] = j
        if None in base or len(basis) != m + len(task.budget):
            raise ArithmeticError("Missing or repeated basis element")
        extra = sorted(set(basis) - set(enumerate(base)))
        cols = [column(task, base, q) for q in extra]
        prices = square([c[1:] for c in cols], [-c[0] for c in cols])
        if prices is None:
            raise ArithmeticError("Singular basis")
        incoming = reduced(task, base, prices)
        if incoming is None:
            answer = [{} for _ in range(m)]
            for (i, j), v in basis.items():
                if i < m and v:
                    answer[i][j] = v
            proof = check(task, answer, prices)
            if not proof.exact:
                raise ArithmeticError("Simplex check failed")
            return proof, answer, prices, step
        if incoming in basis:
            raise ArithmeticError("Basic cost is negative")
        a = [list(r) for r in zip(*(z[1:] for z in cols), strict=True)]
        direction = square(a, [-x for x in column(task, base, incoming)[1:]])
        move = {incoming: Fraction(1), **dict(zip(extra, direction, strict=True))}
        for (i, _), v in list(move.items()):
            if i < m:
                coord = (i, base[i])
                move[coord] = move.get(coord, Fraction(0)) - v
        size, removed = min((basis[x] / -v, x) for x, v in move.items() if v < 0)
        basis[incoming] = Fraction(0)
        for tag, d in move.items():
            basis[tag] += size * d
            if basis[tag] < 0:
                raise ArithmeticError("Negative basic variable")
        if basis.pop(removed):
            raise ArithmeticError("Pivot left nonzero weight")
    raise ArithmeticError("Could not certify within the step bound")
