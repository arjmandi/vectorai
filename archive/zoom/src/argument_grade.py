"""Fidelity before and after removing the single verbatim copy and independent judgments."""

from collections import defaultdict

import numpy as np

from .argument_data import K
from .argument_score import METHODS

DRAWS = 20_000
SEED = 46183
PRIMARY = tuple(("six_" + k, "raw_" + k, "overlap5") for k in ("packed", "adaptive"))
TASK = tuple((name, "direct", "hit4") for name in METHODS[1:])


def clusters(query_ids, body):
    """Connected components under shared debate or identical source wording."""
    n = len(query_ids)
    if n == 0 or len(body) != n or len(set(query_ids)) != n:
        raise ValueError("Check input lists")
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for series in ([s.rsplit("-", 1)[0] for s in query_ids], body):
        first = {}
        for i, k in enumerate(series):
            a = first.setdefault(k, i)
            parent[root(i)] = root(a)
    return np.unique([root(i) for i in range(n)], return_inverse=True)[1]


def addresses(docids, docbody, queryids, body, target):
    if (
        len(docids) != len(docbody)
        or len(queryids) != len(body)
        or len(set(docids)) != len(docids)
        or set(queryids) != set(target)
    ):
        raise ValueError("Missing or repeated source")
    by_id = {x: i for i, x in enumerate(docids)}
    same = defaultdict(list)
    for i, x in enumerate(docbody):
        same[x].append(i)
    if any(len(same[t]) != 1 for t in body):
        raise ValueError("Self-copy count changed")
    remove = np.array([same[t][0] for t in body])
    gold = np.array([by_id.get(target[t], -1) for t in queryids])
    if np.any(gold == remove):
        raise ValueError("Judged item equals verbatim source")
    group = clusters(queryids, body)
    alias = np.array([docids[j] != t for j, t in zip(remove, queryids, strict=True)])
    return remove, gold, group, alias


def exclude(ids, remove):
    if (
        ids.ndim != 2
        or ids.shape != (len(remove), K)
        or ids.dtype.kind not in "ui"
        or np.any(ids < 0)
        or np.any(np.diff(np.sort(ids.astype(np.int64), axis=1), axis=1) <= 0)
    ):
        raise ValueError("Check unique results")
    matches = ids == remove[:, None]
    order = np.argsort(matches, kind="stable", axis=1)
    result = np.take_along_axis(ids, order[:, : K - 1], axis=1)
    if np.any(result == remove[:, None]):
        raise ArithmeticError("Shared source survived")
    return result


def overlap(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Different depths")
    return (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)


def grade(ranks, remove, gold):
    if set(ranks) != set(METHODS) or remove.shape != gold.shape:
        raise ValueError("Check method set")
    ref = ranks["direct"]
    ref4 = exclude(ref, remove)
    panel = {}
    for name in METHODS:
        ids = ranks[name]
        picked = exclude(ids, remove)
        matched = picked == gold[:, None]
        packed = ref if name == "direct" else ranks[name.split("_")[0] + "_packed"]
        panel[name] = dict(
            overlap5=overlap(ref, ids),
            packed5=overlap(packed, ids),
            exact5=(ref == ids).all(1),
            same5=overlap(ref, ids) == 1.0,
            first5=ref[:, 0] == ids[:, 0],
            self5=(ids == remove[:, None]).any(axis=1),
            self_first=ids[:, 0] == remove,
            overlap4=overlap(ref4, picked),
            exact4=(ref4 == picked).all(1),
            hit1=matched[:, 0],
            hit4=matched.any(1),
            reciprocal=(matched / np.arange(1, K)).sum(1),
        )
    return panel


def describe(panel, gold, group, alias):
    data = []
    for subset, mask in (
        ("all", np.ones(len(gold), bool)),
        ("present", gold >= 0),
        ("alias", alias),
        ("same_id", ~alias),
    ):
        if not mask.any():
            continue
        _, inverse, size = np.unique(group[mask], return_inverse=True, return_counts=True)
        for k, r in panel.items():
            direct = panel["direct"]["hit4"][mask]
            hit = r["hit4"][mask]
            if np.any(hit & (gold[mask] < 0)):
                raise ArithmeticError("Impossible hit")
            mean = {key: x[mask].mean() for key, x in r.items()}
            balanced = {
                "equal_" + field: (np.bincount(inverse, weights=r[field][mask]) / size).mean()
                for field in ("overlap5", "overlap4", "hit4")
            }
            data.append(
                dict(
                    subset=subset,
                    method=k,
                    n=len(inverse),
                    clusters=len(size),
                    largest=int(size.max()),
                    missing=int((gold[mask] < 0).sum()),
                    hits=int(hit.sum()),
                    gained=int((hit & ~direct).sum()),
                    lost=int((direct & ~hit).sum()),
                    **mean,
                    **balanced,
                )
            )
    return data


def paired(panel, groups, draws=DRAWS):
    if draws < 1:
        raise ValueError("Invalid trial count")
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = PRIMARY + TASK
    values = np.column_stack([panel[a][m].astype(float) - panel[b][m] for a, b, m in order])
    if len(values) != len(groups) or not np.isfinite(values).all():
        raise ValueError("Invalid grouping")
    total = np.zeros((len(counts), len(order)))
    np.add.at(total, inv, values)
    rng = np.random.default_rng(SEED)
    by_query = np.empty((draws, len(order)))
    equal = np.empty_like(by_query)
    for i in range(0, draws, 256):
        m = min(256, draws - i)
        pick = rng.integers(len(counts), size=(m, len(counts)))
        weight = np.bincount(
            (pick + len(counts) * np.arange(m)[:, None]).ravel(), minlength=m * len(counts)
        ).reshape(m, -1)
        by_query[i : i + m] = (weight @ total) / (weight @ counts)[:, None]
        equal[i : i + m] = weight @ (total / counts[:, None]) / len(counts)
    result = []
    for method, samples, point in (
        ("request", by_query, values.mean(0)),
        ("component", equal, (total / counts[:, None]).mean(0)),
    ):
        for j, (a, b, m) in enumerate(order):
            correction = len(PRIMARY) if j < len(PRIMARY) else len(TASK)
            bound = 0.025 / correction
            lo, hi, lower, upper = np.quantile(samples[:, j], (0.025, 0.975, bound, 1 - bound))
            result.append(
                dict(
                    weight=method,
                    left=a,
                    right=b,
                    metric=m,
                    n=len(groups),
                    components=len(counts),
                    positive=int((values[:, j] > 0).sum()),
                    negative=int((values[:, j] < 0).sum()),
                    estimate=point[j],
                    lo=lo,
                    hi=hi,
                    lower=lower,
                    upper=upper,
                    draws=draws,
                    seed=SEED,
                    correction=correction,
                )
            )
    return result
