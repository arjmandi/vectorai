"""Exact path feasibility in source coordinates, without a precomputed menu."""

from itertools import combinations

from .azalea_scope import contains, spread
from .guten import WIDTHS, check


def length(parts):
    return sum(b - a for a, b in parts)


def minimal(required, budget, limit=3):
    """Enumerate precisely the inclusion-minimal feasible covers of closed runs."""
    check(limit >= 1 and budget >= 0)
    z = spread(required)
    if length(z) > budget:
        return
    if len(z) <= limit:
        yield z
        return
    cost = z[-1][1] - z[0][0]
    gaps = [b[0] - a[1] for a, b in zip(z[:-1], z[1:], strict=True)]
    for cuts in combinations(range(len(gaps)), limit - 1):
        if cost - sum(gaps[i] for i in cuts) > budget:
            continue
        jumps = (-1, *cuts, len(z) - 1)
        yield tuple((z[i + 1][0], z[j][1]) for i, j in zip(jumps[:-1], jumps[1:], strict=True))


def plan(needs, budgets=WIDTHS, limit=3):
    """Return a path witnessing feasibility, or None. Empty levels are allowed."""
    check(len(needs) == len(budgets))

    def visit(i, inherited):
        if i == len(needs):
            return ()
        for z in minimal(inherited + needs[i], budgets[i], limit):
            rest = visit(i + 1, z)
            if rest is not None:
                return (z, *rest)
        return None

    result = visit(0, ())
    if result is not None:
        for i, z in enumerate(result):
            check(len(z) <= limit and length(z) <= budgets[i] and contains(z, needs[i]))
            check(not i or contains(z, result[i - 1]))
    return result


def close(guard, intervals):
    return spread([guard.close(a, b) for a, b in intervals])


def levels(obligations, opportunities, kind="path", budgets=WIDTHS, limit=3):
    check(kind in ("path", "prefix", "local") and len(obligations) == len(budgets))
    result = []
    for j in range(len(budgets)):
        a = j if kind == "local" else 0
        b = len(budgets) if kind == "path" else j + 1
        found = False
        for items in opportunities:
            if not items:
                continue
            demand = tuple(obligations[t] + (items if t >= j else ()) for t in range(a, b))
            fits = plan(demand, budgets[a:b], limit)
            if fits is not None:
                found = True
                break
        result.append(int(found))
    if kind == "path":
        check(all(x <= y for x, y in zip(result[:-1], result[1:], strict=True)))
    return tuple(result)
