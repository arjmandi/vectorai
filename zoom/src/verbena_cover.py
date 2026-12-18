"""Independent per-layer integer search. A cap can weaken a floor but never strengthen it."""

from collections import Counter

import numpy as np

from .guten import check
from .native import extension
from .verbena import CAP, UNIT, atoms, dice
from .verbena_limit import ceiling, merge, required, ticket

VISITS = 1024
FIELDS = (
    "calls",
    "inputs",
    "calls_split",
    "inputs_split",
    "solved",
    "pricing",
    "visits",
    "checks",
    "rows",
    "fractional",
    "prompts",
    "duplicated",
)


def project(m, bag, k, h, lim, paid, price, budget=VISITS, cap=CAP):
    ids = m.ids[h]
    group = {}
    owners = [group.setdefault(i, len(group)) for i in ids]
    bound = UNIT * sum(m.weights[h])
    ceiling = [min(bound, t) if t is not None else bound for t in lim[h]]
    a, b = extension("verbena_cover").cover(
        m.weights[h],
        owners,
        [price[i] for i in group],
        [sorted(bag[i]) for i in ids],
        [i in paid for i in group],
        k[h],
        ceiling,
        cap,
        budget,
    )
    v = np.array([a, b], "i8")
    check(v.shape == (2, 5) and (v[:, 0] <= v[:, 1]).all() and (v[:, 2] <= budget).all())
    return v


def solve(menu, answers, pick, budget=VISITS):
    k = tuple(map(int, pick))
    code = {}
    bag = [frozenset(atoms(a, code)) for a in answers]
    K = [[dice(a, b) for b in bag] for a in bag]
    lim = ceiling(menu, k, K)
    paid = required(menu, bag, menu.path(k))
    p = menu.inputs
    base = ticket(paid, p)
    groups = [set(row) - paid for row in menu.ids]
    counts = Counter(i for g in groups for i in g)
    shares = [6 // max(1, counts[i]) for i in range(len(p))]
    token = [r * s for r, s in zip(p, shares, strict=True)]
    original = []
    split = []
    extra_ticks = 0
    for h in range(3):
        v = project(menu, bag, k, h, lim, paid, p, budget)
        original.append(v)
        if any(counts[i] > 1 for i in groups[h]):
            w = project(menu, bag, k, h, lim, paid, shares, budget)
            z = project(menu, bag, k, h, lim, paid, token, budget)
            split.append((w[1, 0], z[1, 0]))
            extra_ticks += w[:, 2].sum() + z[:, 2].sum()
        else:
            split.append((6 * v[0, 0], 6 * v[1, 0]))
    x = np.stack(original)
    first, second = merge(groups, x[:, :, 0], p)
    a, b = (np.sum(split, axis=0) + 5) // 6
    return (
        base[0] + first,
        base[1] + second,
        base[0] + a,
        base[1] + b,
        *(x[:, :, 0] == x[:, :, 1]).sum(0),
        x[:, :, 2].sum(),
        x[:, :, 3].sum(),
        x[:, :, 4].sum(),
        extra_ticks,
        len(p),
        sum(t > 1 for t in counts.values()),
    )
