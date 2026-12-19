"""Independent optimal certificate by local assignments, THEORY §795."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_inspect import Problem, full
from .guten_windows import exact


@dataclass(frozen=True)
class Local:
    choice: tuple
    cost: int
    width: int
    peak: int
    tested: int


def bits(code):
    while code:
        yield (code & -code).bit_length() - 1
        code &= code - 1


def local_minimum(p, answers, costs, initial=None):
    k = p.count
    prices = exact(costs, "i8")
    check(prices.shape == (k,) and (prices > 0).all() and prices.astype("d").sum() <= (1 << 52))
    check(len(answers) == k)
    actual = tuple(p.verify(j, a) for j, a in enumerate(answers))
    target = full(actual, p.n, p.widths)
    earliest = tuple(target.x[::-1])
    need = (p.pressure(target.x) > 0) | (len(p.widths) * p.cap > target.total)
    if initial is None:
        initial = range(k)
    first = {j: actual[j] for j in initial}
    ans, pressure = p.upper(first)
    check(not pressure.any() and ans.same(target))
    best = int(prices[list(first)].sum())
    forced = int(prices[need].sum())
    check(forced <= best)
    width = peak = tested = 0
    active = []
    table = {0: (forced, 0)}
    w = int(p.widths[-1])
    for j in map(int, np.argsort(p.left, kind="stable")):
        active = [i for i in active if int(p.right[i]) - 1 >= int(p.left[j]) - w + 1] + [j]
        width = max(width, len(active))
        mask = sum(1 << i for i in active)
        choices = (True,) if need[j] else (False, True)
        proposed = {}
        for paid, history in table.values():
            for buy in choices:
                cost = paid + (int(prices[j]) if buy and not need[j] else 0)
                if cost > best:
                    continue
                code = history | (int(buy) << j)
                key = code & mask
                if key not in proposed or proposed[key] > (cost, code):
                    proposed[key] = (cost, code)
        check(proposed)
        peak = max(peak, len(proposed))
        local = Problem(p.left[active], p.right[active], p.cap[active], p.n, p.widths)
        table = {}
        for key, pair in proposed.items():
            decisions = {u: actual[i] for u, i in enumerate(active) if key & (1 << i)}
            z, _ = local.upper(decisions)
            tested += 1
            if z.total < target.total or (z.total == target.total and tuple(z.x[::-1]) >= earliest):
                table[key] = pair
        check(table)
    cost, code = min(table.values())
    choice = tuple(bits(code))
    check(cost == int(prices[list(choice)].sum()))
    result, unseen = p.upper({j: actual[j] for j in choice})
    check(not unseen.any() and result.same(target))
    return Local(choice, cost, width, peak, tested)
