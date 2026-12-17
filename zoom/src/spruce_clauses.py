"""Use the original numerical columns with posting counts shared at clause boundaries."""

import numpy as np

from .guten import check
from .guten_clauses import CUTS, Clauses


def describe(library, dictionary, questions, data, rows, cols, kind):
    """rows and cols explicitly specify every candidate used for this calculation."""
    check(kind in CUTS and rows.ndim == 1 and len(rows) > 0 and rows.shape == cols.shape)
    check((rows >= 0).all() and (rows < len(questions)).all() and (np.diff(rows) >= 0).all())
    check((cols >= 0).all() and (cols < data["ids"].shape[1]).all())
    cores = data["ids"][rows, cols]
    g, p, sizes = library.sample(cores)
    a, b = p.T
    first = library.levels[a]
    last = library.levels[b]
    width = b - a
    hard = library.hard[b - 1] - library.hard[a]
    soft = library.soft[b - 1] - library.soft[a]
    x = {}

    def add(name, v):
        check(name not in x)
        x[name] = v

    def fetch(k):
        return data[k][rows, cols][g]

    for name, val in (("begin", first), ("end", last)):
        add(name, val)
        add(name + "_hard", val >= 3)
        add(name + "_break", val == 4)
        add(name + "_clause", val >= 2)
    add("length", width)
    add("small", np.maximum(0, 12 - width))
    add("long", np.maximum(0, width - 48))
    add("hard", hard)
    add("soft", soft)
    add("density", soft / width)
    mid = (a + b - 1) * 0.5
    add("margin", np.minimum(a - fetch("start"), fetch("stop") - b))
    add("offset", mid - 0.5 * (fetch("left") + fetch("right") - 1))
    add("balance", np.abs(x["offset"]))
    check(((mid >= fetch("left")) & (mid < fetch("right"))).all())
    matches = dictionary.clues(rows, p, sizes)
    for name, h in zip(
        ("words", "distinct", "weighted", "all", "peakweight"), matches.T, strict=True
    ):
        add(name, h)
        if name != "peakweight":
            add(name + "_per", h / np.sqrt(5 + width))
    if kind != "blind":
        for name in ("peak", "locus"):
            term = fetch(name)
            add(name + "_inside", (term >= a) & (term < b))
            add(name + "_delta", np.abs(mid - term))
            add(name + "_past", np.maximum(0, a - term))
            add(name + "_prior", np.maximum(0, term - b + 1))
    if kind in ("reply", "blind"):
        u, v = fetch("coords")[:, :2].T
        mid_ans = (u + v - 1) * 0.5
        add("answer_inside", (a <= u) & (v <= b))
        add("answer_start", u - a)
        add("answer_end", b - v)
        add("center_error", np.abs(mid - mid_ans))
        add("center_scaled", np.abs(mid - mid_ans) / width)
        add("margin_paid", fetch("reply_margin"))
        add("inside_confidence", x["answer_inside"] * np.clip(x["margin_paid"], -8, 8))
        add("edge_distance", np.minimum(u - a, b - v))
        add("proximity", np.abs(mid - mid_ans) / np.sqrt(width))
        starts = fetch("starts")
        start, stop, mass = np.moveaxis(starts, 2, 0)
        within = (a[:, None] <= start) & (stop <= b[:, None])
        add("inside_mass", (mass * within).sum(1))
        add("inside_density", x["inside_mass"] / np.sqrt(width))
        add("starts", ((a[:, None] <= start) & (start < b[:, None])).sum(1))
    matrix = np.column_stack(list(x.values())).astype("f")
    check(np.isfinite(matrix).all() and matrix.shape == (len(p), len(x)))
    return Clauses(p, g, sizes, tuple(x), matrix)
