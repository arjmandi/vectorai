"""Enumerate every starting stage and threshold and keep an exact integer work bill."""

import numpy as np

from .council import STEPS, native
from .crest import ensure
from .velocity_apply import FOUR, QWEN, STOPS

GOALS = ("teacher", "human", "half")


def options(p, offer, start):
    """Early choices and full fallback. The last column still pays earlier probes."""
    fees = offer.work(start)
    answers = np.column_stack([offer.answer, p["teacher"]])
    price = np.column_stack(
        [p["unit"][:, None] * np.array(STOPS[:-1]) + fees[None, :], native(p) + fees[-1]]
    )
    return table(p, answers, price)


def table(p, answers, price):
    a = answers == p["human"][:, None]
    return np.stack(
        (price, answers == p["teacher"][:, None], a, a & p["hard"][:, None]), axis=2
    ).astype(np.int64)


def fixed(p, offer):
    result = table(
        p, offer.answer, p["unit"][:, None] * np.array(STOPS[:-1]) + offer.fixed[None, :]
    )
    for j, d in enumerate(STOPS[:-1]):
        yield offer.name + "_stop_" + str(d) + "_0", result[:, j]


def completed(p):
    for name, cost in (("full", native(p)), ("tile", p["unit"] * QWEN.layers + FOUR)):
        yield name + "_stop_36_0", table(p, p["teacher"][:, None], cost[:, None])[:, 0]


def route(p, offer, start, cut):
    if cut is None:
        ensure(start == STEPS)
        return np.full(len(p["unit"]), STEPS, int), next(completed(p))[1]
    ensure(start < STEPS and np.isfinite(cut))
    j = np.arange(STEPS)
    slot = np.where((offer.confidence >= cut) & (j >= start), j, STEPS).min(1)
    data = options(p, offer, start)
    return slot, data[np.arange(len(slot)), slot]


def thresholds(p, offer, start):
    # At descending cutoffs only an earlier crossing can change the price.
    q = offer.confidence[:, start:]
    n, remaining = q.shape
    data = options(p, offer, start)
    order = np.argsort(-q.ravel(), kind="stable")
    row, offset = np.divmod(order, remaining)
    end = (offset + start).tolist()
    item = row.tolist()
    levels = q.ravel()[order]
    boundary = np.r_[levels[:-1] != levels[1:], True]
    stop = [STEPS] * n
    changes = np.zeros((len(row), 4), np.int64)
    for k, (i, j) in enumerate(zip(item, end, strict=True)):
        if j < stop[i]:
            changes[k] = data[i, j] - data[i, stop[i]]
            stop[i] = j
    cumulative = data[:, STEPS].sum(0) + changes.cumsum(0)
    return levels[boundary], cumulative[boundary]


def key(goal, x, baseline):
    # Avoid floating point constraints on tiny validation counts.
    ensure(goal in GOALS)
    cost, agree, correct, hard = (x[k] for k in ("ops", "same", "correct", "hard"))
    tie = x["start"], -float("inf") if x["cut"] is None else -x["cut"]
    if goal == "teacher":
        if (baseline["n"] - agree) * 200 > baseline["n"]:
            return None
        return cost, -agree, *tie
    if goal == "human":
        if (baseline["correct"] - correct) * 200 > baseline["n"] or (
            baseline["hard"] - hard
        ) * 200 > baseline["difficult"]:
            return None
        return cost, -correct, -hard, *tie
    if cost * 2 > baseline["ops"]:
        return None
    return -correct, -hard, -agree, cost, *tie


def ref(p):
    a = native(p)
    correct = p["teacher"] == p["human"]
    return dict(
        n=len(a),
        difficult=int(p["hard"].sum()),
        ops=int(a.sum()),
        correct=int(correct.sum()),
        hard=int((correct & p["hard"]).sum()),
    )


def select(p, offer):
    b = ref(p)
    best = {}
    count = 0

    def add(start, cut, v):
        nonlocal count
        count += 1
        ops, same, correct, hard = map(int, v)
        x = dict(
            method=offer.name, start=start, cut=cut, ops=ops, same=same, correct=correct, hard=hard
        )
        for goal in GOALS:
            t = key(goal, x, b)
            if t is not None and (goal not in best or t < best[goal][0]):
                best[goal] = t, x

    add(STEPS, None, next(completed(p))[1].sum(0))
    for j in range(STEPS):
        levels, totals = thresholds(p, offer, j)
        for a, v in zip(levels, totals, strict=True):
            add(j, float(a), v)
    ensure(set(best) == set(GOALS))
    for g in GOALS:
        z = best[g][1]
        _, actual = route(p, offer, z["start"], z["cut"])
        ensure(actual.sum(0).tolist() == [z[h] for h in ("ops", "same", "correct", "hard")])
        yield dict(goal=g, candidates=count, **z)
