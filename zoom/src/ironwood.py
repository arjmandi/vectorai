"""Oracle price of replacing old source positions, independently of any proposed menu."""

from dataclasses import dataclass

import numpy as np

from .azalea_grade import readout
from .azalea_scope import spread
from .guten import WIDTHS, check

INF = 225
PRICES = (0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 112, 160, 224)
SCOPES = ("plain", "guard")


def words(runs):
    return frozenset(i for a, b in runs for i in range(a, b))


def runs(ids):
    result = []
    for i in sorted(ids):
        if result and result[-1][1] == i:
            result[-1] = (result[-1][0], i + 1)
        else:
            result.append((i, i + 1))
    return tuple(result)


def partition(path, guard):
    """The first level of a word is also the first level of its whole protected atom."""
    check(path[0] <= path[1] <= path[2])
    atoms = []
    done = set()
    for r, group in enumerate(path):
        for i in sorted(group - done):
            if i in done:
                continue
            a, b = guard.close(i, i + 1) if guard is not None else (i, i + 1)
            atom = frozenset(range(a, b))
            check(not (done & atom) and atom <= group)
            atoms.append((r, atom))
            done.update(atom)
        check(done == group)
    return atoms


def compressed(items):
    states = {(0, 0, 0): ()}
    for level, group in items:
        nxt = {}
        for m, choices in states.items():
            for stop in range(level, 4):
                z = tuple(m[t] + len(group) * int(level <= t < stop) for t in range(3))
                nxt.setdefault(z, choices + (stop,))
        states = nxt
    return states


def singles(counts, fixed, need):
    e = [max(0, f - m) for f, m in zip(need, fixed, strict=True)]
    for i in (1, 0):
        e[i] = max(e[i], e[i + 1] - counts[i + 1])
    if e[0] > counts[0]:
        return None
    return tuple(e)


@dataclass(frozen=True)
class Witness:
    price: int
    path: tuple
    states: int
    optimistic: int


def price(a, atoms, target, level, widths=WIDTHS):
    check(
        len(widths) == 3
        and 0 <= level < 3
        and all(len(x) <= w for x, w in zip(a, widths, strict=True))
    )
    if len(target) > widths[level]:
        return Witness(INF, (), 0, INF)
    need = tuple(0 if t < level else max(0, len(a[t] | target) - widths[t]) for t in range(3))
    lower = max(need)
    large = []
    arrivals = [set(), set(), set()]
    if lower:
        for first, group in atoms:
            if target & group:
                check(group <= target)
            elif len(group) == 1:
                arrivals[first].update(group)
            else:
                large.append((first, group))
    counts = tuple(map(len, arrivals))
    quick = singles(counts, (0, 0, 0), need)
    states = {(0, 0, 0): tuple(t for t, _ in large)} if quick is not None else compressed(large)
    best = INF
    for m, choices in states.items():
        small = singles(counts, m, need)
        if small is None:
            continue
        expense = max(v + w for v, w in zip(m, small, strict=True))
        if expense < best:
            best, plan, u = expense, choices, small
            if best == lower:
                break
    check(lower <= best < INF)
    omitted = [set(), set(), set()]
    for (first, group), stop in zip(large, plan, strict=True):
        for t in range(first, stop):
            omitted[t].update(group)
    missing = set()
    rebuilt = []
    for t in range(3):
        missing = set(sorted(missing | arrivals[t])[: u[t]])
        check(len(missing) == u[t])
        x = a[t] - omitted[t] - missing
        rebuilt.append(x | target if t >= level else x)
        check(len(rebuilt[-1]) <= widths[t])
    check(rebuilt[0] <= rebuilt[1] <= rebuilt[2] and target <= rebuilt[level])
    check(best == max(len(old - new) for old, new in zip(a, rebuilt, strict=True)))
    return Witness(best, tuple(rebuilt), len(states), lower)


def solve(a, intervals, guard=None, widths=WIDTHS):
    atoms = partition(a, guard)
    best = [Witness(INF, (), 0, INF) for _ in range(3)]
    targets = sorted({guard.close(u, v) if guard else (u, v) for u, v, _ in intervals})
    for left, right in targets:
        if right - left > widths[-1]:
            continue
        target = frozenset(range(left, right))
        for t in range(3):
            if not best[t].price:
                continue
            row = price(a, atoms, target, t, widths)
            if row.price < best[t].price:
                best[t] = row
    check(best[0].price >= best[1].price >= best[2].price)
    return best


def validate(shelf, protection, mark, spans, base, on):
    a = tuple(words(spread(z)) for z in base)
    coverage = solve(a, spans, protection if on else None)
    for i, z in enumerate(coverage):
        if z.price == INF:
            continue
        for t, point in enumerate(z.path):
            out = readout(shelf, protection, runs(point), mark, spans)
            check(out[1] == len(point) <= WIDTHS[t] and not (on and out[5]))
            check(t < i or out[0] == 1)
    return np.array([[x.price, x.optimistic, x.states] for x in coverage], "i8")
