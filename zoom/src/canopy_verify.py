"""Inside-population reconstruction, predictive calibration and bootstrap statistics."""

from collections import defaultdict

import numpy as np

from .beacon import locate
from .beacon_field import BITS, SIZE
from .beacon_stats import draws, interval, totals, transforms
from .canopy import Law, projected, require
from .canopy_fit import CATEGORIES, OTHERS, before
from .rank_forecast import opening

MASKS = np.arange(128)
COUNT = SIZE[:128]
RISK = BITS[:128, :7].astype(float)
SAFE = (MASKS[:, None] & MASKS) == 0
DEPTHS = (0, 1, 2, 4, 8, 16, 32, 48)
ABLATED = ("none", "independent", "common", "sum")


def observed_risks(y, raw, grades, source):
    i, j = np.nonzero(source)
    c = before(y, raw)[i, j][np.arange(len(i))[:, None], OTHERS[j]]
    risk = c.astype(np.int32) @ (1 << np.arange(7))
    rank = np.argsort(opening(y), axis=1)[i, j]
    return np.column_stack((j, rank, risk, grades[i, j, 1]))


def strata(cases):
    j, rank, risk, f = np.asarray(cases).T
    require(
        len(f) > 0
        and np.isfinite(cases).all()
        and (f >= 0).all()
        and (f <= 1).all()
        and all(
            np.all((v >= 0) & (v < m) & (v == np.floor(v)))
            for v, m in [(j, 8), (rank, 8), (risk, 128)]
        ),
        "Wrong case table",
    )
    for detail, ids, n in [("rank", j, 8), ("both", j * 8 + rank, 64)]:
        for unit, w in zip(CATEGORIES, (f, 1 - f, np.ones_like(f)), strict=True):
            counts = np.zeros((n, 128))
            np.add.at(counts, (ids.astype(int), risk.astype(int)), w)
            positive = counts.sum(1) > 0
            yield detail, unit, counts[positive]


def distribution(counts):
    mass = counts.sum(1)
    freq = counts / mass[:, None]
    truth = freq @ SAFE.astype(float)
    p = np.clip(freq @ RISK, 0, 1)
    b = np.clip(1 - freq[:, 0], 0, 1)
    np.testing.assert_allclose(1 - truth[:, 1 << np.arange(7)], p, atol=1e-12)
    np.testing.assert_allclose(1 - truth[:, 127], b, atol=1e-12)
    np.testing.assert_allclose(projected(p, b), b, atol=1e-12)
    return mass, truth, p, b


def estimates(p, b):
    for depth in DEPTHS:
        law = Law.from_probabilities(p, b, depth)
        yield "entropy", depth, law.table()
        if depth == DEPTHS[-1]:
            for key in ABLATED:
                yield key, -1, law.table(key)


def diagnostics(cases):
    """Report weighted mean error, equal weight per subset within a reported column."""
    for detail, unit, counts in strata(cases):
        w, truth, p, b = distribution(counts)
        for key, depth, prediction in estimates(p, b):
            diff = prediction - truth
            for k in (0, 1, 2, 3, 4, 5, 6, 7, "interior"):
                subset = (COUNT >= 2) & (COUNT <= 6) if k == "interior" else COUNT == k
                d = diff[:, subset]

                def average(value, w=w):
                    return float(np.average(value.mean(1), weights=w))

                yield dict(
                    condition=detail,
                    category=unit,
                    rule=key,
                    depth=depth,
                    rivals=k,
                    groups=len(w),
                    mass=float(w.sum()),
                    subsets=int(subset.sum()),
                    truth=average(truth[:, subset]),
                    model=average(prediction[:, subset]),
                    bias=average(d),
                    mae=average(np.abs(d)),
                    rmse=np.sqrt(average(d * d)),
                    maximum=float(np.abs(d).max()),
                )


def predictive(y, raw, grades, source, forecast):
    """Predicting events of the correct candidate on held data. Signal is always from cheap rows."""
    i, j = np.nonzero(source)
    _, _, obs, f = observed_risks(y, raw, grades, source).T
    risk = SAFE[obs.astype(int)].astype(float)
    selected = (COUNT >= 2) & (COUNT <= 6)
    for k, (group, w) in enumerate(zip(CATEGORIES, (f, 1 - f, np.ones_like(f)), strict=True)):
        p = forecast.rival[i, k, j][np.arange(len(i))[:, None], OTHERS[j]]
        b = forecast.any[i, k, j]
        law = Law.from_probabilities(p, b)
        movement = np.abs(law.union - b)
        for rule in ("entropy", *ABLATED):
            estimate = law.table(rule)
            for tag, sub in (("one", COUNT == 1), ("interior", selected), ("all", COUNT == 7)):
                scores = estimate[:, sub]
                err = scores - risk[:, sub]

                def mean(value, w=w):
                    return float(np.average(value.mean(axis=1), weights=w))

                yield dict(
                    category=group,
                    rule=rule,
                    rivals=tag,
                    n=len(f),
                    mass=float(w.sum()),
                    observations=int(sub.sum()),
                    projected=float(np.average(movement > 1e-12, weights=w)),
                    movement=float(np.average(movement, weights=w)),
                    mean=mean(scores),
                    actual=mean(risk[:, sub]),
                    brier=mean(err * err),
                    raw_union=float(np.average(b, weights=w)),
                    raw_union_brier=float(np.average((b - (obs > 0)) ** 2, weights=w)),
                )


def utilities(y, grades, source, forecast):
    i, j = np.nonzero(source)
    prior = forecast.source
    final = np.column_stack((prior, np.maximum(0, 1 - prior.sum(1))))
    target = np.column_stack((source, ~source.any(1))).astype(float)
    lead = locate(y)
    rows = np.arange(len(lead))
    yield dict(
        target="source",
        n=len(rows),
        brier=float(np.square(final - target).sum(1).mean()),
        expected=float(prior[rows, lead].mean()),
        actual=float(target[rows, lead].mean()),
    )
    for ix, key, values in ((0, "cheap", forecast.cheap), (1, "paid", forecast.paid)):
        prediction = values[i, j]
        response = grades[i, j, ix]
        yield dict(
            target=key,
            n=len(i),
            brier=float(np.mean((prediction - response) ** 2)),
            expected=float(prediction.mean()),
            actual=float(response.mean()),
        )


def append_grounded(ledger, decision):
    rows = totals(ledger, decision)
    index, ids = np.unique(ledger.article, return_inverse=True)
    require(len(index) == len(rows), "Wrong articles")
    here = decision["f1"] * decision["source"]
    full = ledger.f1[:, -1] * ledger.source[:, -1]
    for key, scores in [("grounded", here), ("grounded_delta", here - full)]:
        total = np.bincount(ids, weights=scores)
        require(len(total) == len(rows), "Wrong aggregates")
        for r, value in zip(rows, total, strict=True):
            r[key] = float(value)
    return rows


def intervals(entries, queue, repetitions=10000):
    count = defaultdict(int)
    for row in entries[queue[0]]:
        count[row["panel"]] += 1
    w = draws(list(count.values()), repetitions)
    keys = ("grounded", "grounded_delta")
    primary = transforms(entries[queue[0]], w, keys)
    for label in queue:
        values = transforms(entries[label], w, keys)
        for key, v in values.items():
            yield dict(method=label, measure=key, **interval(v))
        yield dict(
            method=label,
            measure="primary_minus_method",
            **interval(primary["grounded"] - values["grounded"]),
        )
