"""Propose a basis, reconstruct rational mixtures, and independently check the bounds."""

from fractions import Fraction
from itertools import combinations as choose

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from .menu_bound import SCALE, check


def square(a, b):
    """Solve tiny integer bases in rational arithmetic. A singular candidate need not be used."""
    if len(a) != len(b) or any(len(row) != len(b) for row in a):
        raise ValueError("Nonsquare system")
    t = [[Fraction(x) for x in (*row, r)] for row, r in zip(a, b, strict=True)]
    for j in range(len(t)):
        h = next((k for k in range(j, len(t)) if t[k][j]), None)
        if h is None:
            return None
        t[h], t[j] = t[j], t[h]
        t[j] = [x / t[j][j] for x in t[j]]
        for k, r in enumerate(t):
            if k != j and r[j]:
                t[k] = [x - r[j] * y for x, y in zip(r, t[j], strict=True)]
    return [v[-1] for v in t]


def direction(task, x):
    """Represent a basic solution by one main method per block and <= k splits."""
    start = 0
    base = []
    columns = []
    for i, group in enumerate(task.blocks):
        values = x[start : start + len(group)]
        m = int(np.argmax(values))
        base.append(m)
        for j, y in enumerate(values):
            if j != m and y > 0:
                columns.append((i, j))
        start += len(group)
    return base, columns


def restore(task, base, columns, proposed):
    n = len(columns)
    k = len(task.budget)
    if n > k:
        return
    q = task.blocks
    used = [sum(q[i][j][h + 1] for i, j in enumerate(base)) for h in range(k)]
    remain = [x - y for x, y in zip(task.budget, used, strict=True)]
    D = [[q[i][j][h] - q[i][base[i]][h] for i, j in columns] for h in range(k + 1)]
    active = sorted(choose(range(k), n), key=lambda s: -sum(proposed[i] for i in s))
    for rows in active:
        coefficients = [D[h + 1] for h in rows]
        v = square(coefficients, [remain[h] for h in rows])
        if v is None or any(w < 0 or w > 1 for w in v):
            continue
        weights = [{j: Fraction(1)} for j in base]
        for (i, j), w in zip(columns, v, strict=True):
            if w:
                weights[i][j] = w
                weights[i][base[i]] -= w
        if any(s[j] < 0 for j, s in zip(base, weights, strict=True)):
            continue
        weights = [{j: w for j, w in s.items() if w} for s in weights]
        if any(sum(w * x for w, x in zip(v, D[h + 1], strict=True)) > remain[h] for h in range(k)):
            continue
        prices = square(list(zip(*coefficients, strict=True)), [-x for x in D[0]])
        assert prices is not None
        primary = [Fraction(0)] * k
        for h, z in zip(rows, prices, strict=True):
            primary[h] = max(Fraction(0), z)
        yield weights, primary


def solve(task, reference=0, unit=SCALE):
    """The LP proposes active options only. Never trust its objective or feasibility."""
    m = len(task.blocks)
    n = sum(map(len, task.blocks))
    # Divide by the common score scale, leaving expected losses as sums of score points.
    equal = csr_matrix(
        (np.ones(n), np.arange(n), np.r_[0, np.cumsum(list(map(len, task.blocks)))]), shape=(m, n)
    )
    flat = np.asarray([z for b in task.blocks for z in b], float) / float(unit)
    solve = linprog(
        flat[:, 0],
        flat[:, 1:].T,
        np.array(task.budget, float) / float(unit),
        equal,
        np.ones(m),
        bounds=(0, None),
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not solve.success:
        raise ArithmeticError(solve.message)
    p = [max(Fraction(0), Fraction(-float(x))) for x in solve.ineqlin.marginals]
    # The complete verifier is a safe upper bound if some optimal basis is degenerate.
    best = [{reference: Fraction(1)} for _ in task.blocks]
    cert = check(task, best, p)
    base, columns = direction(task, solve.x)
    k = len(task.budget)
    if len(columns) > k + 3:
        raise ArithmeticError("Unexpectedly dense simplex solution")
    for d in reversed(range(min(len(columns), k) + 1)):
        for chosen in choose(columns, d):
            for weights, prices in restore(task, base, chosen, p):
                proof = check(task, weights, prices)
                if proof.low > cert.low:
                    p = prices
                if proof.high < cert.high:
                    best = weights
                cert = check(task, best, p)
                if cert.exact:
                    return cert, best, p
    # A degenerate optimum may have fewer positive split columns than
    # nonzero prices. Start with simple rational prices and then try
    # zero-weight columns whose reduced costs suggest an exact tie.
    candidate = [x.limit_denominator(10**6) for x in p]
    simple = check(task, best, candidate)
    if simple.low > cert.low:
        p, cert = candidate, simple
    if not cert.exact and len(columns) < k:
        pool = []
        from math import lcm

        scale = lcm(*(x.denominator for x in p))
        units = [scale, *(int(x * scale) for x in p)]
        for i, block in enumerate(task.blocks):
            anchor = block[base[i]]
            for j, v in enumerate(block):
                if (i, j) in columns or v == anchor:
                    continue
                gap = abs(sum((x - y) * u for x, y, u in zip(v, anchor, units, strict=True)))
                if gap * 10**7 <= unit * scale:
                    pool.append((gap, i, j))
        pool = [(i, j) for _, i, j in sorted(pool)[:8]]
        for d in range(1, k - len(columns) + 1):
            for extra in choose(pool, d):
                for weights, prices in restore(task, base, columns + list(extra), p):
                    proof = check(task, weights, prices)
                    if proof.low > cert.low:
                        p = prices
                    if proof.high < cert.high:
                        best = weights
                    cert = check(task, best, p)
                    if cert.exact:
                        return cert, best, p
    return cert, best, p
