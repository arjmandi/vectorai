"""Exact path marginals conditional on a length triple, including forced matches."""

import numpy as np

from .guten import check
from .poppy_decision import decide

SUBJECTS = (
    "field_joint",
    "field_answer",
    "field_evidence",
    "direct_joint",
    "direct_answer",
    "direct_evidence",
    "former",
)
FORMER = "magnolia.integral_exact_100_0__coupled"
COLUMNS = ("f1", "hit", "em", "length", "words")
FLAGS = ("paths", "unique_path", "display_fixed", "reply_fixed", "same_reply", "same_display")
TARGETS = (4, 6, 8, 12, 16, 24)
TYPES = ("normalized", "generated", "characters")
FAMILIES = ("selected", "paired", "independent")
WIDTHS = (48, 112, 224)
INPUTS = ("answer", "output", "chars", "unique_answer", "repeat", "capped")


def marginals(allowed, edges):
    """Count all compatible triples through each node. Column = one constraint."""
    a, b, c = (np.asarray(z, dtype="i8") for z in allowed)
    left_link, right_link = (np.asarray(e, dtype="i8") for e in edges)
    left, right = left_link.T @ a, right_link @ c
    mass = (a * (left_link @ (b * right)), b * left * right, c * (right_link.T @ (b * left)))
    n = mass[1].sum(0)
    check(all(np.array_equal(w.sum(0), n) for w in mass))
    return mass, n


def grid(x):
    a, b, c, d, e, f = x.astype("d").T
    values = {}
    for tag, s in zip(TYPES, (a, b, c / 6), strict=True):
        values[tag + "_max"] = s
        values[tag + "_log"] = np.log1p(s)
        for t in TARGETS:
            values[f"{tag}_clip{t}"] = np.minimum(s, t)
            values[f"{tag}_near{t}"] = -np.abs(s - t)
            values[f"{tag}_lognear{t}"] = -np.abs(np.log1p(s) - np.log1p(t))
    for k, u in (("distinct", d), ("penalized", d - 0.5 * e)):
        values[k] = u
        values[k + "_cap"] = u - 24 * f
    return tuple(values), np.stack(list(values.values()), axis=1)


def labels():
    rules, _ = grid(np.zeros((1, 6)))
    return (
        tuple(f"{name}_{t}" for t in FAMILIES for name in SUBJECTS)
        + ("uniform",)
        + tuple(k + "_" + d for k in rules for d in ("nested", "free"))
    )


def plan(x, choice, edges):
    check(choice.shape == (len(SUBJECTS), 3))
    n = np.cumsum([0] + [len(z) for z in x])
    _, v = grid(np.concatenate(x))
    policies = decide(np.split(v, n[1:3]), edges)
    selected, legal, independent = [], [], []
    for h, z in enumerate(x):
        selected.append((np.arange(len(z))[:, None] == choice[:, h]).astype("i8"))
        legal.append(z[:, None, 0] == z[choice[:, h], 0])
        independent.append(legal[-1] / legal[-1].sum(0))
    check(all(link[choice[:, i], choice[:, i + 1]].all() for i, link in enumerate(edges)))
    counts, total = marginals([np.column_stack([z, np.ones(len(z), bool)]) for z in legal], edges)
    check((total > 0).all())
    rates = []
    for h, z in enumerate(x):
        mine = selected[h]
        mass = counts[h] / total
        pick = np.arange(len(z))[:, None] == policies[:, h]
        rates.append(np.column_stack([mine, mass[:, :-1], independent[h], mass[:, -1], pick]))
        check(
            np.allclose(rates[-1].sum(0), 1) and np.all(counts[h][:, :-1][mine.astype(bool)] >= 1)
        )
    return rates, total


def evaluate(rates, total, y, choice):
    """The last column of y identifies equal replies and never participates in planning."""
    out = []
    stats = []
    n = len(SUBJECTS)
    for i, (w, g) in enumerate(zip(rates, y, strict=True)):
        value = w.T @ g[:, [0, 1, 2, 5, 6]]
        check(
            np.allclose(value[:n, 3], value[n : n * 2, 3])
            and np.allclose(value[:n, 3], value[n * 2 : n * 3, 3])
        )
        out.append(value)
        alias = g[:, -1].astype("i8")
        same = alias[:, None] == alias[choice[:, i]]
        match = w[:, n : n * 2]
        stats.append(
            np.stack(
                [
                    total[:-1],
                    total[:-1] == 1,
                    (match > 0).sum(0) == 1,
                    ((match > 0) & ~same).sum(0) == 0,
                    (match * same).sum(0),
                    match[choice[:, i], np.arange(n)],
                ],
                axis=1,
            )
        )
    return np.stack(out, axis=1), np.stack(stats, axis=1)
