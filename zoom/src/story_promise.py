"""Conditional maximum benefit with book and chapter limits and immutable child orders."""

import heapq
from dataclasses import dataclass

import numpy as np

from .story_order import Schedule, chapter
from .story_upper import Utility


@dataclass(frozen=True)
class Decision:
    count: list[int]
    words: int
    utility: float
    maximum: int


def allocate(choices, budget):
    """Integer multiple-choice knapsack with zero as a legal choice in every row.

    A row lists (additional words, marginal utility) for the next 0,1,... blocks.
    Prefer more exposed words at equal utility. Report maximum reachable words too.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("Invalid budget")
    for row in choices:
        if not row or tuple(row[0]) != (0, 0):
            raise ValueError("Missing feasible base point")
        last = -1
        for word, value in row:
            if type(word) is not int or word <= last or not np.isfinite(value):
                raise ValueError("Expected strictly increasing positive costs and finite values")
            last = word
    budget = min(budget, sum(r[-1][0] for r in choices))
    value = np.full(budget + 1, -np.inf)
    value[0] = 0.0
    policy = []
    for row in choices:
        new = value.copy()
        arg = np.zeros(len(new), int)
        for k, (w, gain) in enumerate(row[1:], 1):
            if w > budget:
                break
            a = value[:-w] + gain
            better = a > new[w:]
            new[w:][better] = a[better]
            arg[w:][better] = k
        policy.append(arg)
        value = new
    num = budget - int(np.argmax(value[::-1]))
    max_words = int(np.flatnonzero(np.isfinite(value))[-1])
    remain = num
    actions = []
    for row, arg in zip(choices[::-1], policy[::-1], strict=True):
        k = int(arg[remain])
        actions.append(k)
        remain -= row[k][0]
    assert remain == 0
    return Decision(actions[::-1], num, float(value[num]), max_words)


def weave(cost, rate, children, lo, hi):
    """Merge exactly the approved prefixes by current priority and child order."""
    out = []
    index = lo.copy()
    active = []

    def expose(k):
        j = index[k]
        if j < hi[k]:
            i = int(children[k][j][0])
            heapq.heappush(active, (-rate[i], i, k))

    for k in range(len(children)):
        expose(k)
    while active:
        _, _, k = heapq.heappop(active)
        out.append(children[k][index[k]])
        index[k] += 1
        expose(k)
    return out


def blueprint(tree, section, book=(256, 640, 1024), local=(64, 144, 256), guard=None):
    """Compile the root order using exact conditional optimization at paired knots."""
    c = tree.costs
    rate = tree.rate
    section = np.asarray(section)
    for limits in (book, local):
        if (
            len(limits) != len(book)
            or sorted(set(limits)) != list(limits)
            or not all(type(v) is int and v >= 0 for v in limits)
        ):
            raise ValueError("Expected paired strictly increasing word limits")
    if (
        section.shape != c.shape
        or section.dtype.kind not in "iu"
        or section[0] != 0
        or not np.isin(np.diff(section), [0, 1]).all()
    ):
        raise ValueError("Invalid partition")
    boundary = np.diff(section) != 0
    if tree.links[boundary].any() or any(
        (np.diff(h.node)[boundary] == 0).any() for h in tree.bonuses
    ):
        raise ValueError("Utility couples different chapters")
    cuts = np.r_[0, np.flatnonzero(boundary) + 1, len(c)]
    children = [chapter(c, rate, a, b, local) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    if guard is None:
        guard = [True] * len(children)
    if len(guard) != len(children) or not all(type(v) is bool for v in guard):
        raise ValueError("Invalid chapter flags")
    score = Utility(tree)
    tables = []
    for row, protected in zip(children, guard, strict=True):
        chosen = []
        values = [(0, 0.0)]
        spent = 0
        for group in row:
            spent += int(c[group].sum())
            if not local or spent > (local[-1] if protected else book[-1]):
                break
            chosen.extend(group)
            values.append((spent, float(score(sorted(chosen)))))
        tables.append(values)
    last = [0] * len(children)
    used = 0
    blocks = []
    stats = []
    for cap, allowed in zip(book, local, strict=True):
        options = []
        for i, row, protected in zip(last, tables, guard, strict=True):
            base, val = row[i]
            options.append(
                [(x - base, y - val) for x, y in row[i:] if x <= (allowed if protected else cap)]
            )
        step = allocate(options, cap - used)
        reach = used + step.maximum
        updated = [i + j for i, j in zip(last, step.count, strict=True)]
        blocks.extend(weave(c, rate, children, last, updated))
        used += step.words
        earned = sum(t[k][1] for t, k in zip(tables, updated, strict=True))
        stats.append(Decision(updated, used, earned, reach))
        last = updated
    blocks.extend(weave(c, rate, children, last, list(map(len, children))))
    return Schedule.prepare(blocks, c, rate), stats
