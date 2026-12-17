"""Comparable book schedules with one ordered, paid-only callback per decision."""

from dataclasses import dataclass

import numpy as np

from . import cedar, defer, larch
from .alder import calculate
from .alder_read import Plan, acquire
from .guten import check
from .sparse_budget import INDEX


@dataclass(frozen=True)
class Schedule:
    name: str
    rule: object
    solver: str = "gap"
    bins: int = -1

    def __post_init__(self):
        if self.solver == "gap":
            check(isinstance(self.rule, defer.Policy) and self.bins == -1)
        elif self.solver == "heat":
            check(isinstance(self.rule, larch.Rule) and self.bins == -1)
        else:
            check(isinstance(self.rule, cedar.Rule) and self.solver in ("sort", "merge", "enclose"))
            check(self.bins in (0, 8, 128, 4096) and (self.bins or self.solver == "enclose"))

    @property
    def minimum(self):
        if self.solver == "gap":
            return self.rule.minimum
        if self.solver == "heat":
            return int(self.rule.first)
        return 0

    @property
    def maximum(self):
        return self.rule.maximum if self.solver == "gap" else cedar.MAX

    @property
    def family(self):
        return self.rule.family if self.solver == "gap" else "planned"

    def purchase(self, prior, fetch, learned):
        if self.solver == "gap":
            return defer.acquire(self.rule, prior, fetch), 0
        if self.solver == "heat":
            decide = larch.Planner(self.rule, learned[self.rule.field])
        else:
            decide = Decide(self.rule, self.bins, self.solver)
        observation = acquire(prior, fetch, decide)
        return observation, getattr(decide, "fallback", 0)


class Decide:
    def __init__(self, rule, bins, solver):
        self.rule = rule
        self.bins = bins
        self.solver = solver
        self.fallback = 0

    def __call__(self, prior, obtained):
        rule = self.rule
        k = obtained.shape[1]
        if (rule.family == "batch" and k) or (rule.family == "twice" and k > 1):
            return np.zeros(len(prior), "i4")
        q = cedar.state(
            np.column_stack([obtained, prior[:, k:]]), k, rule.temperature, rule.horizon(k)
        )
        result = calculate(self.solver, q, rule, self.bins)
        demand = result.plan.copy()
        self.fallback += int(result.unresolved.sum())
        if self.bins == 0:
            failed = demand < 0
            if failed.any():
                demand[failed] = calculate("merge", q.subset(failed), rule, 4096).plan
        if rule.family == "batch" or (rule.family == "twice" and k):
            return demand
        return np.minimum(demand, 1)


def title(p, solver, m):
    return f"{p.family}_{solver}_{m}"


def panel(rules, primary, learned):
    check(primary.family == "twice" and primary in rules)
    check(tuple(x.family for x in rules) == cedar.FAMILIES)
    items = [
        Schedule(title(p, "sort", 8), p, "sort", 8)
        for p in (primary, *(x for x in rules if x != primary))
    ]
    for m in (8, 128, 4096, 0):
        for kind in ("sort", "merge", "enclose"):
            if (kind == "sort" and m != 128) or (m == 0 and kind == "merge"):
                continue
            items.append(Schedule(title(primary, kind, m), primary, kind, m))
    items.extend(Schedule(name, INDEX[name]) for name in ("next_1_8_6", "second_1_8_5"))
    items.extend(Schedule(f"fixed{k}", defer.fixed(k)) for k in range(10))
    items.extend(Schedule("heat_" + k, learned[k], "heat") for k in larch.FAMILIES)
    check(len(items) == len(set(t.name for t in items)) == 30)
    return {t.name: t for t in items}


def reconstruct(schedule, learned, prior, score, turns):
    """Use only the revealed estimates. No neural replies are fetched or guessed."""
    have = turns > 0
    check(prior.shape == score.shape == turns.shape and prior.ndim == 2 and prior.shape[1] == 32)
    check(np.isfinite(prior).all() and np.isfinite(score).all() and (turns >= 0).all())
    check((score[~have] == prior[~have]).all() and (score <= prior + defer.ALLOWANCE).all())
    order = np.argsort(-prior, axis=1, kind="stable")
    s, t = (np.take_along_axis(x, order, axis=1) for x in (prior, score))
    announced = np.take_along_axis(turns, order, axis=1)
    count = have.sum(1)
    n = len(s)
    check((count >= schedule.minimum).all() and (count <= schedule.maximum).all())
    check(np.array_equal(announced > 0, np.arange(32)[None, :] < count[:, None]))
    expected = np.zeros_like(announced)
    if schedule.solver == "gap":
        for i in range(n):

            def ask(j, i=i):
                check(j < count[i])
                return t[i, j]

            last, batches = defer.itinerary(schedule.rule, s[i], ask)
            check(last == count[i])
            k = 0
            for turn, end in enumerate(batches, 1):
                expected[i, k:end] = turn
                k = end
    elif schedule.solver == "heat":
        rule = schedule.rule
        values = larch.surface(rule.field, learned[rule.field], s, t)
        costs, rounds = larch.simulate(rule.family, rule.first, values)
        j = larch.FEES.index(rule.price)
        check(np.array_equal(costs[:, j], count) and np.array_equal(rounds[:, j], turns.max(1)))
        if rule.family == "batch":
            expected = (announced > 0).astype("i4")
        elif rule.family == "twice":
            expected = (announced > 0) * np.minimum(2, 1 + np.arange(32))
        else:
            expected = (announced > 0) * (1 + np.arange(32))
    else:

        def pay(i, j):
            check(have[i, j].all())
            return score[i, j]

        if schedule.bins:
            logged = cedar.acquire(schedule.rule, prior, pay, schedule.bins)
        else:
            logged = acquire(prior, pay, Plan(schedule.rule, 0))
        expected = np.take_along_axis(logged.turns, order, axis=1)
    check(np.array_equal(announced, expected))
    return int(count.sum())
