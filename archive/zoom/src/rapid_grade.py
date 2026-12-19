"""Paired work summaries, development purchases and retrospective fixed mixtures."""

import numpy as np

from .frontier import upper
from .rapid_service import (
    BM,
    DIRECT,
    FULL,
    LEXICAL,
    NAMES,
    OPTIONS,
    PREFIX,
    PRIMARY,
    PRIOR,
    VARIABLE,
    fixed,
)
from .shelves_grade import resamples, titles
from .vertex_score import indices

FIELDS = (
    "hit",
    "complete",
    "words",
    "seconds",
    "encoding",
    "lexical",
    "scoring",
    "returning",
    "depth",
    "positions",
    "proposed",
    "bytes",
)
CRITERIA = ("hit", "complete", "seconds")
SEED = 99071
PASSES = 20000


def average(books, data, valid=None):
    if data.shape != (len(books), len(OPTIONS), len(FIELDS)) or not np.isfinite(data).all():
        raise ValueError("Check work table")
    idx, sizes = indices(books, np.ones(len(books), bool) if valid is None else valid)
    return titles(data[idx], sizes)


def select(table):
    if set(table) != set(NAMES):
        raise ValueError("Check alternatives")
    start = table[PRIMARY.name]
    selected = []
    for label, group in (("adaptive", VARIABLE), ("fixed", PREFIX), ("prior", PRIOR)):

        def key(plan, base=start):
            row = table[plan.name]
            gap = min(row[m] - base[m] for m in ("hit", "complete"))
            return max(0.0, -0.01 - gap), row["positions"], plan.name

        choice = min(group, key=key)
        missing, charge, name = key(choice)
        selected.append(dict(family=label, name=name, shortfall=missing, positions=charge))
    return selected


def tests(adaptive):
    if adaptive not in VARIABLE:
        raise ValueError("Unregistered adaptive model")
    return (
        *((s, t) for s in (PRIMARY, adaptive) for t in (FULL, DIRECT)),
        (adaptive, PRIMARY),
        (PRIMARY, LEXICAL),
        (PRIMARY, fixed("static", "relative")),
        (PRIMARY, fixed("vector", "relative")),
        (PRIMARY, fixed("faces", "local")),
        (PRIMARY, fixed("faces", "mean")),
    )


def compare(work, adaptive, n=PASSES):
    if (
        work.ndim != 3
        or work.shape[1:] != (len(OPTIONS), len(FIELDS))
        or not np.isfinite(work).all()
        or n < 1
    ):
        raise ValueError("Check group averages")
    if np.min(work[..., FIELDS.index("seconds")]) <= 0:
        raise ValueError("Check timers")
    parts = resamples(np.random.default_rng(SEED), "title", [1] * len(work), n)
    z = np.concatenate(
        (
            work.mean(0, keepdims=True),
            (parts @ work.reshape(len(work), -1)).reshape(n, *work.shape[1:]),
        )
    )
    rows = []
    for a, b in tests(adaptive):
        for m in CRITERIA:
            x = z[:, OPTIONS.index(a), FIELDS.index(m)]
            y = z[:, OPTIONS.index(b), FIELDS.index(m)]
            v = y / x if m == "seconds" else x - y
            lo, hi, left, right = np.quantile(v[1:], [0.025, 0.975, 0.025 / 30, 1 - 0.025 / 30])
            rows.append(
                dict(
                    method=a.name,
                    control=b.name,
                    metric=m,
                    value=x[0],
                    reference=y[0],
                    estimate=v[0],
                    lo=lo,
                    hi=hi,
                    lower=left,
                    upper=right,
                    draws=n,
                    seed=SEED,
                )
            )
    if len(rows) != 30:
        raise ArithmeticError("Unexpected comparison count")
    return rows, matched(z, adaptive)


def matched(z, adaptive):
    rows = []
    k = OPTIONS.index(adaptive)
    fixed_policy = [j for j, p in enumerate(OPTIONS) if p not in VARIABLE]
    same = [OPTIONS.index(p) for p in (BM, *PREFIX, *PRIOR)]
    for label, subset in (("direct", fixed_policy), ("same", same)):
        for price in ("seconds", "depth", "positions"):
            for quality in ("hit", "complete"):
                x = z[:, subset, FIELDS.index(price)]
                y = z[:, subset, FIELDS.index(quality)]
                allowance = z[:, k, FIELDS.index(price)]
                observed = z[:, k, FIELDS.index(quality)]
                interp = upper(x, y, allowance[:, None])
                delta = observed - interp.value[:, 0]
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                a, b = (subset[u[0, 0]] for u in (interp.left, interp.right))
                rows.append(
                    dict(
                        family=label,
                        price=price,
                        quality=quality,
                        method=adaptive.name,
                        budget=allowance[0],
                        observed=observed[0],
                        hull=interp.value[0, 0],
                        difference=delta[0],
                        lower=lo,
                        upper=hi,
                        first=NAMES[a],
                        second=NAMES[b],
                        share_second=interp.weight[0, 0],
                    )
                )
    return rows
