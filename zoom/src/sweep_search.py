"""Generate candidate inequalities with floating-point pricing. Always replay the final bound."""

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .beacon import require
from .channel import pack_policy
from .menu_bound import Problem
from .menu_search import solve
from .native import extension
from .sweep import UNIT, F


class Pricing:
    def __init__(self, profiles, mode):
        self.mode = mode
        self.profiles = profiles
        self.data = [(t.grade / F, t.sorted(), t.eligible(mode)) for t in profiles]
        self.native = extension("sweep")

    def best(self, idx, prices):
        value, order, legal = self.data[idx]
        t = self.profiles[idx]
        return self.native.find(value @ prices, t.cut, t.start, order, legal)

    def separate(self, mu, above):
        prices = np.asarray(mu, float)
        require(prices.shape == (4,) and np.all(prices >= 0), "Negative prices")
        for idx, t in enumerate(self.profiles):
            quoted, terminal = self.best(idx, prices)
            for gate, (val, a, b) in enumerate(quoted):
                if val > above + 1e-7:
                    continue
                op, fee = int(a), int(b)
                depth = t.design(gate, op, fee)
                options = terminal[np.arange(t.n), depth]
                column = t.column(self.mode, gate, op, fee, options)
                true = (column[0] + np.dot(column[1:], prices)) / UNIT
                require(abs(val - true) < 1e-6 * (1.0 + abs(val)), "Bad pricing return")
                yield (
                    true,
                    column,
                    dict(profile=idx, gate=gate, opening=op, fee=fee, terminal=options),
                )


def restricted(columns, budget):
    rows = np.asarray(columns, dtype=float) / UNIT
    out = linprog(
        rows[:, 0],
        rows[:, 1:].T,
        np.array(budget, float) / UNIT,
        A_eq=np.ones((1, len(rows))),
        b_eq=np.ones(1),
        bounds=(0, None),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    require(out.success, "No feasible restricted solution")
    return out.fun, np.maximum(0, -out.ineqlin.marginals)


def generate(profiles, counts, mode, limit=120):
    problem = Pricing(profiles, mode)
    n = counts[0]
    budget = tuple(t * F for t in counts)
    columns = [[8 * n * UNIT, 0, 0, 0, 0]]
    actions = [None]
    found = {tuple(columns[0])}
    log = []
    for step in range(limit):
        top, mu = restricted(columns, budget)
        fee = mu @ np.asarray(budget, float) / UNIT
        candidates = list(problem.separate(mu, top + fee))
        lower = min([8 * n] + [v for v, _, _ in candidates]) - fee
        log.append(
            dict(
                mode=mode,
                iteration=step,
                columns=len(columns),
                feasible=top / n,
                proposed=lower / n,
                **dict(zip(("f1", "source", "late", "hard"), mu, strict=True)),
            )
        )
        before = len(columns)
        for _, row, act in candidates:
            if tuple(row) not in found:
                found.add(tuple(row))
                columns.append(row)
                actions.append(act)
        if len(columns) == before or top - lower <= 1e-8:
            break
    else:
        raise ArithmeticError("Unfinished dual pricing")
    task = Problem([columns], budget)
    status, weights, prices = solve(task, unit=UNIT)
    if not status.exact:
        from .channel_polish import optimize

        status, weights, prices, _ = optimize(task, weights)
    require(status.exact, "Nonzero restricted gap")
    (mix,) = weights
    active = []
    use = {}
    for j, w in sorted(mix.items()):
        use[len(active)] = Fraction(w)
        item = actions[j]
        if item is not None:
            item = {**item, "terminal": item["terminal"].tolist()}
        active.append(item)
    proof = dict(mode=mode, actions=active, **pack_policy([use], prices))
    return proof, log
