"""Grade the frozen decisions, including exact fractional upper limits at each budget."""

import csv

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration_addresses import Surface
from src.enumeration_metrics import measure, stats
from src.rungs import allowance
from src.rungs_grade import effects, fixed, oracle, rate
from src.rungs_policy import MAIN, groups, key, keys
from src.rungs_signals import order
from src.tally_choice import LEVELS
from src.tally_data import STAGES, encode
from src.tally_grade import expansion, levels
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .referral_grade import truth
from .rungs_fit import FILE, seal
from .tally_display import replies
from .tally_select import data_for, frozen


def load(data):
    verify("RUNGS-LOCK.sha256")
    with (RESULTS / "rungs_lock.csv").open(newline="") as file:
        (held,) = list(csv.DictReader(file))
    if digest(FILE) != held["sha256"] or int(held["plans"]) != len(keys()):
        raise ArithmeticError("Changed activation report")
    paid = {}
    with np.load(FILE) as f:
        costs = f["tokens"]
        rank = f["rank"]
        if (
            str(f["ids"]) != identity(data)
            or not np.array_equal(rank, order(data))
            or not np.array_equal(costs, [sum(map(len, encode(q.x).pieces)) for q in data])
        ):
            raise ArithmeticError("Inconsistent inputs")
        for size, budget, name in keys():
            z = f[key(size, budget, name)]
            if z.shape != (len(data),) or not np.isin(z, (0, 1, 2)).all():
                raise ValueError("Wrong number of exits")
            for ids in groups(rank, size):
                if z[ids] @ costs[ids] > allowance(costs[ids], budget):
                    raise ArithmeticError("Budget exceeded")
            paid[size, budget, name] = z
    return costs, rank, paid


def grade(control, charges, budget, size, groups, oracle_counts, inputs, totals, names, depth):
    extra = int(control @ charges)
    w = 1.0 + extra / charges.sum()
    best, i, j, share = fixed(totals, depth, w)
    data = dict(
        size=size,
        budget=budget,
        fraction=w / 3,
        fixed=best[0],
        first=names[i[0]],
        second=names[j[0]],
        share=share[0],
    )
    if size != MAIN:
        return data, []
    rows = []
    for label, amount in (("matched", extra), ("limit", groups)):
        r = oracle(oracle_counts, charges, amount)
        rows.append(
            dict(
                budget=budget,
                rule=label,
                extra=amount,
                fraction=(1 + amount / charges.sum()) / 3,
                actual=inputs,
                **r,
            )
        )
    return data, rows


def main():
    seal()
    for name in ("RUNGS-GRADE-CODE", "TALLY-RESULTS"):
        verify(name + ".sha256")
    data = data_for("valid")
    frozen_choices = frozen()
    names = list(frozen_choices)
    addresses = replies(data)
    c, rank, routes = load(data)
    refs, family, masks = truth(data)
    surfaces = [Surface.from_request(r.x) for r in data]

    def value(view):
        return np.array([measure(x, g, p) for x, g, p in zip(surfaces, refs, view, strict=True)])

    display = {k: levels(k, addresses) for k in names}
    center = {k: value(v["center"]) for k, v in display.items()}
    snapshot = np.stack([rate(center[k]) for k in names], axis=1)
    totals = snapshot.sum(0, keepdims=True)
    depth = np.array([STAGES.index(frozen_choices[k].depth) + 1 for k in names])
    orders = [f"count{k}" for k in STAGES]
    all_counts = np.stack([rate(center[k]) for k in orders], axis=1)
    values = np.stack([center[k] for k in orders], axis=1)
    output, frontier, limits, zoom, views = [], [], [], [], []
    paired = {"full": all_counts[:, 2]}
    positions = np.arange(len(c))
    for (size, f, policy), mode in routes.items():
        charged = c * (mode + 1)
        item = values[positions, mode]
        current = stats(item)
        if f == 500 and size == MAIN:
            paired[policy] = rate(item)
        for group, ids in masks.items():
            output.append(
                dict(
                    method=policy,
                    size=size,
                    budget=f,
                    scope=group,
                    four=(mode[ids] == 0).sum(),
                    eight=(mode[ids] == 1).sum(),
                    twelve=(mode[ids] == 2).sum(),
                    cost=charged[ids].sum(),
                    full=3 * c[ids].sum(),
                    work=charged[ids].sum() / (3 * c[ids].sum()),
                    **stats(item[ids]),
                )
            )
        if policy != "index":
            continue
        envelope, rows = grade(
            mode,
            c,
            f,
            size,
            sum(allowance(c[g], f) for g in groups(rank, size)),
            all_counts,
            current["em_f1"],
            totals,
            names,
            depth,
        )
        frontier.append(dict(**envelope, achieved=current["em_f1"]))
        limits += rows
        if size == MAIN:
            shown = {}
            for level in LEVELS:
                seen = [display[orders[t]][level][i] for i, t in enumerate(mode)]
                shown[level] = seen
                metrics = value(seen)
                if level == "center" and not np.array_equal(item, metrics):
                    raise ArithmeticError("Wrong routed answer identity")
                views.append(dict(budget=f, level=level, **stats(metrics)))
            for a, b in zip(LEVELS[:-1], LEVELS[1:], strict=True):
                z = expansion(surfaces, refs, shown[a], shown[b])
                if z["dropped"] or z["moved"]:
                    raise ArithmeticError("Lost an existing address")
                zoom.append(dict(budget=f, prior=a, next=b, **z))
    price = c * (routes[MAIN, 500, "index"] + 1)
    comparisons = effects(family, snapshot, depth, c, price, paired)
    write("rungs_scores", output)
    write("rungs_frontier", frontier)
    write("rungs_limits", limits)
    write("rungs_views", views)
    write("rungs_changes", zoom)
    write("rungs_effects", comparisons)
    print("work", price.sum(), 3 * c.sum(), "panels", len(output), "comparisons", len(comparisons))


if __name__ == "__main__":
    main()
