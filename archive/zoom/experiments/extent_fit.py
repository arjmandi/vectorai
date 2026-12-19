"""Select the smoothing scales on pairs of development books only."""

from collections import defaultdict

import numpy as np

from src.breadth import first
from src.extent import BASE, METHODS, OPTIONS, SEARCH, Law, allocate, combine, inputs
from src.reciprocal_grade import Labels
from src.vertex_study import verify

from .common import write
from .reciprocal_select import panel
from .volume_data import gold


def development():
    for name in ("PLAN", "FIT-PLAN", "CODE"):
        verify(f"EXTENT-{name}.sha256")
    groups, rank, active = [], [], []
    for x, y in panel("val"):
        p, addresses = inputs(x, y)
        labels = Labels.from_edition(x, gold(x.book))
        groups.append(p)
        rank.append(first(labels.support, labels.need, addresses))
        active.append(labels.mapped)
    return combine(groups), np.concatenate(rank), np.concatenate(active)


def points(rank, depth):
    h = (rank > 0).sum(1)
    if np.min(h) < 1:
        raise ValueError("Check number of references")
    c = rank.max(1)[:, None] <= depth
    f = sum((x[:, None] > 0) & (x[:, None] <= depth) for x in rank.T) / h[:, None]
    return c, f


def measure(rank, width, mask):
    c, f = points(rank, width)
    four = mask & (rank[:, -1] > 0)
    if not four.any():
        raise ValueError("Missing subgroup")
    a, b, u, v = c[mask].mean(), f[mask].mean(), c[four].mean(), f[four].mean()
    return dict(complete=a, fraction=b, four=u, coverage=v, utility=(a + 0.5 * b + u + 0.5 * v) / 2)


def main():
    data, rank, ok = development()
    if not np.array_equal(np.unique(data.book), np.arange(16, 24)):
        raise ValueError("Check development edition order")
    scores = defaultdict(list)
    table, audit = [], []
    for i in range(4):
        hold = data.book % 4 == i
        fit = ~hold & ok
        world = data.select(hold)
        law = Law(data.features[fit], rank[fit])
        pred = law.read(world.features)
        audit.append(
            dict(
                fold=i,
                fit=sum(fit),
                valid=sum(hold & ok),
                test=sum(hold),
                features=data.features.shape[1],
                error=pred.error,
            )
        )
        for name, grid in OPTIONS.items():
            for value in grid:
                width = allocate(world, pred.value(name, value, world))[:, SEARCH - BASE]
                for b in np.unique(world.book):
                    active = (world.book == b) & ok[hold]
                    row = measure(rank[hold], width, active)
                    scores[name, value].append(row["utility"])
                    table.append(dict(method=name, value=value, book=b, n=sum(active), **row))
        print("held", i, audit[-1], flush=True)
    choice = {}
    for name, grid in OPTIONS.items():
        if any(len(scores[name, p]) != 8 for p in grid):
            raise ArithmeticError("Missing books")
        choice[name] = max(grid, key=lambda p: np.mean(scores[name, p]))
    choice.update(raw=0.0, next=choice["field"], size=0.0)
    print("choice", choice, flush=True)
    write("extent_folds", audit)
    write("extent_grid", table)
    write("extent_choices", [dict(method=k, value=choice[k]) for k in METHODS])


if __name__ == "__main__":
    main()
