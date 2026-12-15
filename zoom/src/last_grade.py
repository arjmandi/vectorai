"""Coverage, costs, and the price of keeping a previous answer."""

import numpy as np

from .last import CUTS, cheapest
from .shelves_grade import resamples
from .vertex_score import group

LABELS = ("joint", "opens3", "opens8", "opens32", "complete8", "complete32", "kept8", "kept32")
DRAWS = 20000


def complete(ids, meta):
    """The same definition of complete support as the earlier novel reader."""
    if (
        ids.ndim != 2
        or len(ids) != meta.n
        or ids.dtype.kind not in "ui"
        or ids.min() < 0
        or ids.max() >= len(meta.lengths)
        or np.any(np.diff(np.sort(ids.astype(np.int64), axis=1), axis=1) == 0)
    ):
        raise ValueError("Check retained addresses")
    found = (ids[meta.rows[meta.evid]] == meta.addr[:, None]).any(axis=1)
    hits = np.zeros(len(meta.rows), bool)
    np.logical_or.at(hits, meta.evid, found)
    all_seen = np.bincount(meta.rows, weights=hits, minlength=meta.n) == meta.needed
    any_seen = np.bincount(meta.rows, weights=hits, minlength=meta.n) > 0
    return np.column_stack((all_seen, any_seen, np.sum(meta.lengths[ids], axis=1)))


def metrics(tab, meta, method):
    last = tab["last"]
    good = tab["depth"][:, method] >= last
    joint = np.all(good, axis=1)
    spans = np.cumsum([0, *CUTS])
    results = []
    for u, k in enumerate(CUTS):
        raw = tab["support"][:, method, spans[u] : spans[u + 1]]
        safe = tab["kept"][:, method, :k]
        fine = tab["truth"][:, :k]
        initial = tab["initial"][:, :k]
        exact = np.all(raw == fine, axis=1)
        if not np.array_equal(exact, good[:, u]) or np.any(safe[joint] != fine[joint]):
            raise ValueError("Depth and ranking disagree")
        a = complete(raw, meta)
        b = complete(safe, meta)
        c = complete(fine, meta)
        d = complete(initial, meta)
        results.append(
            dict(
                joint=joint,
                exact=exact,
                protected_exact=np.all(safe == fine, axis=1),
                coarse_exact=np.all(initial == fine, axis=1),
                min_open=last[:, u],
                opened=tab["depth"][:, method, u],
                calls=tab["calls"][:, method, u],
                positions=tab["work"][:, method, u],
                min_positions=tab["minimum"][:, u],
                dropped=(tab["drop"][:, method, u - 1] if u else np.zeros(meta.n)),
                churn=(tab["move"][:, method, u - 1] if u else np.zeros(meta.n)),
                complete=a[:, 0],
                kept=b[:, 0],
                full=c[:, 0],
                coarse=d[:, 0],
                any=a[:, 1],
                kept_any=b[:, 1],
                full_any=c[:, 1],
                coarse_any=d[:, 1],
                words=a[:, 2],
                kept_words=b[:, 2],
                full_words=c[:, 2],
                coarse_words=d[:, 2],
                gained=(a[:, 0] > c[:, 0]),
                lost=(a[:, 0] < c[:, 0]),
                preserved=(a[:, 0] < b[:, 0]),
                displaced=(a[:, 0] > b[:, 0]),
            )
        )
    return results


def limits(last, good, bounds, opened, k):
    fixed, width, lower, i, j, f = cheapest(last, int(good.sum()), k, bounds)
    n = len(last)
    need = int(good.sum())
    oracle = (k * (n - need) + np.sort(last)[:need].sum()) / n
    active = opened.mean()
    if oracle > active + 1e-10 or lower + 1e-10 < oracle:
        raise ArithmeticError("Inconsistent work limits")
    return dict(
        correct=need,
        fixed=fixed,
        fixed_mean=width,
        fixed_ratio=width / active,
        lower=lower,
        low=i,
        high=j,
        probability=f,
        mixture_ratio=lower / active,
        oracle=oracle,
        best_possible=lower / oracle,
    )


def pairs(books, raw, baseline, draws=DRAWS):
    f = np.column_stack(
        (
            raw[0]["joint"].astype(float),
            *(r["opened"].astype(float) - c["opened"] for r, c in zip(raw, baseline, strict=True)),
            *(r["complete"].astype(float) - r["full"] for r in raw[1:]),
            *(r["kept"].astype(float) - r["complete"] for r in raw[1:]),
        )
    )
    if f.shape != (len(books), len(LABELS)) or draws < 1:
        raise ValueError("Check paired requests")
    work = group(books)
    names = np.unique(work)
    matrix = np.vstack([f[work == b].mean(axis=0) for b in names])
    weights = resamples(np.random.default_rng(45108), "title", [1] * len(names), draws)
    tail = 0.025 / len(LABELS)
    ci = np.quantile(weights @ matrix, (0.025, 0.975, tail, 1 - tail), axis=0).T
    return [
        dict(
            metric=key,
            works=len(names),
            questions=len(f),
            pooled=pooled,
            value=x,
            lo=a,
            hi=b,
            lower=c,
            upper=d,
        )
        for key, pooled, x, (a, b, c, d) in zip(
            LABELS, f.mean(axis=0), matrix.mean(axis=0), ci, strict=True
        )
    ]
