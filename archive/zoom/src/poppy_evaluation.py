"""Literal containment, generated-answer grades and expansion failures. No model fits."""

import numpy as np

from .guten import check
from .poppy_decision import book, labels

OUTPUT = (
    "f1",
    "hit",
    "em",
    "polarity",
    "blank",
    "length",
    "words",
    "pieces",
    "markers",
    "partial",
    "broken",
)
CHANGE = (
    "drop",
    "twice",
    "up",
    "support_drop",
    "retained",
    "lost",
    "lost_hit",
    "changed_polarity",
    "always_equal",
    "new",
    "new_drop",
    "new_better",
    "new_same",
    "f1worse48",
    "f1worse112",
)


def intersections(g):
    result = []
    node_sets = [[{j for a, b in d for j in range(a, b)} for d in level] for level in g.levels]
    for j, e in enumerate(g.edges):
        loss = np.asarray([[len(x - y) for y in node_sets[j + 1]] for x in node_sets[j]], "i")
        check(np.array_equal(loss == 0, e))
        result.append(loss)
    return tuple(result)


def losses(cases, address):
    v = np.empty((*address.shape[:2], 2), "i")
    for j, c in enumerate(cases):
        for h, a in enumerate(intersections(c.graph)):
            v[j, :, h] = a[address[j, :, h], address[j, :, h + 1]]
    return v


def evaluate(rows, order, missing, ordered):
    check(tuple(order) == OUTPUT + ("answer",))
    check(rows.ndim == 4 and rows.shape[-2:] == (3, len(order)) and np.isfinite(rows).all())
    check(rows.shape[:2] == missing.shape[:2] and missing.shape[2] == 2)
    check((rows >= 0).all() and (rows[..., 0:2] <= 1).all() and (rows[..., 10] == 0).all())
    check((rows[..., 6] <= [48, 112, 224]).all())
    check((missing >= 0).all() and not missing[:, ordered].any())
    f, h = rows[..., 0], rows[..., 1]
    drop = np.diff(f, axis=2) < -1.0e-10
    gain = np.diff(f, axis=2) > 1.0e-10
    fresh = np.diff(h, axis=2) > 0
    lost = np.diff(h, axis=2) < 0
    check((~lost | (missing > 0)).all())
    transitions = [
        drop.any(2),
        drop.all(2),
        gain.any(2),
        (drop & fresh).any(2),
        (missing == 0).all(2),
        missing.sum(2),
        lost.any(2),
        (np.diff(rows[..., 3], axis=2) != 0).any(2),
        (np.diff(rows[..., 11], axis=2) == 0).all(2),
        fresh.sum(2),
        (fresh & drop).sum(2),
        (fresh & gain).sum(2),
        (fresh & ~(drop | gain)).sum(2),
        drop[:, :, 0],
        drop[:, :, 1],
    ]
    totals = rows[..., : len(OUTPUT)].sum(0)
    paths = np.stack(transitions, axis=2).sum(0, dtype="i8")
    check(
        paths.shape == (len(ordered), len(CHANGE)) and (paths[:, 9] == paths[:, 10:13].sum(1)).all()
    )
    return totals, paths


def unpack(data):
    names = data["policies"].tolist()
    config = book(names)
    check(
        labels(config) == data["names"].tolist()
        and data["metrics"].tolist() == list(OUTPUT)
        and data["change"].tolist() == list(CHANGE)
    )
    values = data["values"]
    stats = data["paths"]
    n = len(data["books"])
    check(len(set(data["books"])) == n)
    check(
        values.shape == (n, len(config), 3, len(OUTPUT))
        and stats.shape == (n, len(config), len(CHANGE))
    )
    check((values >= 0).all() and (values[..., :5] <= 30 + 1e-8).all() and (stats >= 0).all())
    check((values[..., 10] == 0).all())
    ordered = np.array([k.mode == "nested" for k in config])
    check((stats[:, ordered, 4] == 30).all() and not stats[:, ordered, 5].any())
    return config, values, stats
