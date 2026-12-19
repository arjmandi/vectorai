"""A common DAG of intact quotations, from rigid and flexible response laws."""

from dataclasses import dataclass

import numpy as np

from .alignment import ragged, scores
from .alignment_pick import best
from .edit_graph import Paths, indicator
from .overview import BUDGETS


def pooled(data, name="mix"):
    direct = data["direct"].astype("d")
    small = np.mean([data["count" + str(i)] for i in [5, 12, 22]], axis=0, dtype="d")
    if name == "direct":
        return direct
    if name == "count":
        return small
    if name == "mix":
        return 0.5 * (direct + small)
    if name in data:
        return data[name].astype("d")
    raise ValueError(name)


def endpoints(data, name="mix", mode=2):
    a = pooled(data, name)
    match = a[:, :, mode] if mode < 2 else a[:, :, :2].mean(2)
    return match, a[0, :, 2]


def estimates(basis, data, mode="area", temperature=1.0):
    # The forecast for each unit at each level is a distribution on paths.
    if mode == "prior":
        p = np.full((len(data["direct"]), 3, basis.shape[1]), 1.0 / basis.shape[1])
    else:
        z = np.mean([data[mode + str(i)] for i in (5, 12, 22)], axis=0, dtype="d")
        p = z.clip(min=1.0e-14) ** (1 / temperature)
        p /= p.sum(2, keepdims=True)
    y = p.transpose(1, 0, 2) @ basis.reshape(3, basis.shape[1], -1)
    return y.reshape(3, len(p), basis.shape[-1], basis.shape[-1])


def order(a):
    return np.argsort(-a, kind="stable")


def fill(keep, seq, words, cap):
    selected = set(keep)
    left = cap - sum(int(words[j]) for j in selected)
    if left < 0:
        return None
    for i in seq:
        j = int(i)
        if j in selected:
            continue
        if words[j] <= left:
            selected.add(j)
            left -= int(words[j])
    return tuple(sorted(selected))


def layouts(table, local, words, tokens, amount, size):
    words = np.asarray(words)
    tokens = np.asarray(tokens)
    n = len(words)
    if n < 1 or n > 63 or np.min(words) <= 0 or amount.shape != (n, 3):
        raise ValueError("Check shortlist")
    first = [(j,) for j in range(n) if words[j] <= BUDGETS[0]]
    if not first:
        first = [()]
    sets = [dict.fromkeys(first), {}, {}]
    priority = amount / (size[None, :] + tokens[:, None].astype("d"))
    seed = []
    for z in [priority[:, 0], local[:, 0], priority[:, 1], local[:, 1]]:
        pool = order(np.where(words <= 48, z, -np.inf))
        seed.extend([(int(j),) for j in pool[:4] if words[j] <= 48])
    seed = list(dict.fromkeys(seed))
    total = rounds = edges = 0
    slack = 0.0
    records = {}

    def add(j, x):
        if x is None:
            return
        if sum(words[i] for i in x) > BUDGETS[j]:
            raise ArithmeticError("Over budget")
        sets[j][x] = None

    def plan(j, a, k, control=False, allowed=None):
        nonlocal total, rounds, edges, slack
        step = (table.shape[-1] - 1) // k
        x = table[j, :, ::step, ::step]
        s = best(x, words, tokens, BUDGETS[j], size[j], a, allowed, control, False)
        total += 1
        rounds += s.steps
        edges += s.edges
        slack = max(slack, s.slack)
        add(j, s.sites)
        return s.sites

    def greedy(j, a, key, cap=None):
        add(j, fill(a, order(key), words, cap or BUDGETS[j]))

    # Include independently optimized force-free menus at each level.
    for j in (1, 2):
        for k in (4, 8, 16, 32):
            records[f"grid_{k}_{j}"] = plan(j, (), k)
        records[f"total_{j}"] = plan(j, (), 1, True)
        for key in (local[:, j], priority[:, j], amount[:, j] / (tokens + 3)):
            for cap in (BUDGETS[j], int(0.77 * BUDGETS[j])):
                greedy(j, (), key, cap)
    # Alternatives conditional on the best short protagonists of each model.
    for i, a in enumerate(seed):
        pos = np.arange(n)
        for key in (
            local[:, 1],
            priority[:, 1],
            amount[:, 1] / (tokens + 0.5) ** 0.77,
            local[:, 1] - 0.03 * np.abs(pos - a[0]),
        ):
            greedy(1, a, key)
        m = plan(1, a, 8)
        m2 = plan(1, a, 1, True)
        if i < 5:
            plan(2, m, 16)
            plan(2, m2, 1, True)
            plan(1, a, 32)
    # Every possible opening, including a low ranking one, has a path.
    for a in first:
        if not any(set(a) <= set(b) for b in sets[1]):
            greedy(1, a, local[:, 1])
    for i, b in enumerate(sets[1]):
        greedy(2, b, local[:, 2])
        greedy(2, b, amount[:, 2] / (tokens + 0.5) ** 0.74)
        if i < 18:
            plan(2, b, 8)
            greedy(2, b, priority[:, 2], 181)
    # Backward composition, holding the likely detailed explanations fixed.
    for k in (4, 8, 16, 32):
        p = records[f"grid_{k}_2"]
        plan(1, (), 8, False, p)
    graph = Graph.build([list(q) for q in sets], n)
    return graph, dict(calls=total, steps=rounds, edges=edges, slack=slack)


@dataclass
class Graph:
    levels: list
    masks: list
    paths: Paths
    items: list

    @classmethod
    def build(cls, levels, n):
        masks = [indicator(u, n) for u in levels]
        return cls(levels, masks, Paths.from_indicators(masks), [ragged(x) for x in levels])

    def match(self, table, slots=None, upper=False):
        return [
            scores(t, *packed, slots, upper) for t, packed in zip(table, self.items, strict=True)
        ]

    def lengths(self, tokens, size):
        return [m @ tokens + size[i] for i, m in enumerate(self.masks)]

    def simple(self, amount, rule):
        values = []
        for j, m in enumerate(self.masks):
            a = m * amount[None, :, j]
            if rule == "sum":
                x = a.sum(1)
            elif rule == "max":
                x = a.max(1)
            elif rule == "euclidean":
                x = np.sqrt((a * a).sum(1))
            elif rule == "root":
                x = a.sum(1) / np.sqrt(m.sum(1).clip(min=1))
            else:
                raise ValueError(rule)
            values.append(x)
        return values

    def times(self, tokens, scale, values):
        return [2 * x / c for x, c in zip(values, self.lengths(tokens, scale), strict=True)]

    def solve(self, levels, free=False, weight=(1.0, 1.0, 1.0)):
        p = self.paths.best([x * w for w, x in zip(weight, levels, strict=True)], free)
        return tuple(self.levels[k][s] for k, s in enumerate(p))
