"""Minimum hindsight payment for one specific display in one realized instance."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .veto import certificate, reduce


@dataclass(frozen=True)
class Bound:
    compulsory: tuple
    shortened: tuple
    best: tuple
    states: int
    branches: int
    tests: int


def minimum(public, actual, bills, result, rate):
    x = result.result.x
    k = len(bills)
    widths = public.problem.widths
    check(k == len(actual) == public.problem.count == len(public.problem.cap))
    check((bills > 0).all() and bills.dtype.kind in "iu")

    def paid(k):
        return sum(int(bills[j]) for j in k)

    def prepare(items):
        state = public.new()
        for j in items:
            t = actual[j]
            state.reveal(j, t.spans, t.weight)
        return state

    # Hold the reported positions fixed for every deletion.
    def sufficient(items):
        z = certificate(prepare(items), rate, x if rate else None)
        return z.finished if rate else z.finished and z.position.same(result.result)

    check(sufficient(result.order))
    full = set(range(k))
    forced = tuple(i for i in result.order if not sufficient(full - {i}))
    best, budget, _ = reduce(public, result, actual.__getitem__, rate, bills)
    shortened = best
    check(set(forced) <= set(best) and sufficient(best))
    p, q = ratio = rate or (1, 1)
    if rate is None:
        for i in full - set(forced):
            a = public.supports(i)
            any_fit = np.any((x[-1] <= a[:, 0]) & (a[:, 1] <= x[-1] + widths[-1]))
            check(public.problem.cap[i] == 0 or not any_fit)
    # A branch with effect zero cannot break the selected tie or strict violation.
    upper = paid(best)
    paths = [frozenset(forced)]
    visited = set()
    edges = 0
    use_x = [int(t.amount(x, widths).sum()) for t in actual]
    while paths:
        s = paths.pop()
        if s in visited or paid(s) >= upper:
            continue
        visited.add(s)
        comp = certificate(prepare(s), ratio, x)
        if comp.finished:
            best = tuple(sorted(s))
            upper = paid(s)
            continue
        alt = comp.rival.x
        more = []
        for j in full - s:
            diff = p * int(actual[j].amount(alt, widths).sum()) - q * use_x[j]
            change = int(comp.influence[j]) - diff
            check(change >= 0)
            if change > 0:
                more.append((change, j))
        check(more)
        for _, j in sorted(more):
            paths.append(s | {j})
            edges += 1
    check(set(forced) <= set(best) and sufficient(best))
    return Bound(
        forced, shortened, best, len(visited), edges, 3 + len(result.order) + budget + len(visited)
    )
