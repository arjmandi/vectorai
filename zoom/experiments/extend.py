"""Fresh unlabelled-at-serving whole-library questions with a visible reading cost."""

import time

import numpy as np
import orjson
import pandas as pd

from src.coverage import OFFSETS, choose
from src.data import CACHE, OUT, RESULTS, key
from src.effort import assign, distance
from src.index import terms
from src.wordfield import Library, engine, prepare

from .common import bootstrap, write

COUNTS = tuple(range(1, 17))


def panel():
    inv = pd.read_csv(RESULTS / "relic_inventory.csv")
    seen = set(inv.digest)
    titles = sorted(inv[inv.tag == "val"].book.unique())
    assert len(titles) == 17 and set(titles).isdisjoint(inv[inv.tag != "val"].book)
    articles = orjson.loads((CACHE / "relic_val.json").read_bytes())
    records = []
    for _, name, id_ in sorted((key(id_), t, id_) for t in titles for id_ in articles[t]["quotes"]):
        left, i, m, right = articles[name]["quotes"][id_]
        a, b = " ".join(left).strip(), " ".join(right).strip()
        if not a and not b:
            continue
        fingerprint = key(" ".join(terms(a + " " + b)))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        records.append((fingerprint, name, a, b, i, m))
    hashes, tags, before, r, s, n = zip(*records, strict=True)
    source = {t: articles[t]["sentences"] for t in titles}
    first = np.r_[0, np.cumsum([len(x) for x in source.values()])]
    target = np.array([i + first[titles.index(name)] for i, name in zip(s, tags, strict=True)])
    header = [dict(digest=q, book=t, length=m) for q, t, m in zip(hashes, tags, n, strict=True)]
    return source, list(zip(before, r, strict=True)), header, target, np.asarray(n), first


def gather():
    source, q, header, target, length, edges = panel()
    name = "extension"
    write(name + "_inventory", header)
    machine = engine()
    t0 = time.perf_counter()
    lib = Library(source, machine)
    built = time.perf_counter() - t0
    assert np.array_equal(edges, lib.bounds)
    t0 = time.perf_counter()
    loc, v, work = lib.table.peaks([prepare(*a) for a in q])
    elapsed = time.perf_counter() - t0
    assert np.isfinite(v).all() and (v >= 0).all()
    counts = np.array([len(row.split()) for title in source.values() for row in title])
    np.savez(
        CACHE / "more.npz", loc=loc, v=v, edges=edges, counts=counts, target=target, length=length
    )
    phases = [
        dict(
            books=len(source),
            n=len(q),
            sentences=len(counts),
            grams=lib.table.terms,
            built=built,
            search=elapsed,
            events=work[:, 0].mean(),
            visits=work[:, 1].mean(),
        )
    ]
    print(phases[0], flush=True)
    write(name + "_time", phases)


def data():
    with np.load(CACHE / "more.npz") as f:
        loc, v, edges, counts, start, size = [
            f[k] for k in ["loc", "v", "edges", "counts", "target", "length"]
        ]
    groups = pd.read_csv(RESULTS / "extension_inventory.csv").book.to_numpy()
    return loc, v, edges, counts, start, size, groups


def posterior(v):
    off, length = OFFSETS.T
    valid = (off <= 2) & (off + length > 2)
    f = np.load(OUT / "interval_prior.npy")
    ratio = valid * f[length - 1] / np.bincount(length, weights=valid.astype(float))[length]
    probability = np.maximum(v, 1.0e-20) ** 2
    return (probability / probability.sum(1, keepdims=True))[:, :, None] * ratio


def display(loc, k, word, start, size):
    slots = np.broadcast_to(k, len(loc))
    active = np.arange(loc.shape[1])[None, :] < slots[:, None]
    masked = np.where(active, loc, word.size + 10)
    ordered = np.sort(masked, axis=1)
    ordered[~active] = 2
    w = np.r_[0, word.cumsum()]
    base = ordered - 2
    stop = ordered + 3
    prev = np.maximum(base, np.column_stack([np.zeros(len(loc), int), stop[:, :-1]]))
    full = (((base <= start[:, None]) & (stop >= start[:, None] + size[:, None])) & active).any(1)
    target = 0
    for j in range(5):
        x = start[:, None] + j
        target += ((base <= x) & (x < stop) & active).any(1) & (size > j)
    anywhere = target == size
    words = ((w[stop] - w[base]) * active).sum(1)
    distinct = ((stop - prev) * active).sum(1)
    new = ((w[stop] - w[prev]) * active).sum(1)
    assert (new <= words).all() and (anywhere >= full).all()
    return dict(
        full=full.astype(float),
        union=anywhere.astype(float),
        recall=target / size,
        windows=slots,
        unique=distinct,
        words=words,
        new_words=new,
    )


def best_mixture(values, limit, cost, target):
    # Upper envelope of all mixtures of two fixed policies under one resource constraint.
    vals = [(v[target].mean(), v[cost].mean(), name) for name, v in values.items()]
    best = None
    for a, c, x in vals:
        if c > limit + 1.0e-8:
            continue
        if best is None or a > best[0]:
            best = (a, x, x, 1.0)
        for b, d, y in vals:
            if d <= limit or d <= c:
                continue
            t = np.clip((d - limit) / (d - c), 0.0, 1.0)
            value = t * a + (1 - t) * b
            if value > best[0]:
                best = (value, x, y, t)
    if best is None:
        raise ValueError("No matching budget")
    return best


def score():
    loc, v, edges, counts, start, size, groups = data()
    cfg = "extension"
    n = len(loc)
    g = np.searchsorted(edges[1:], loc, side="right")
    lo, hi = edges[g], edges[g + 1]
    mass = posterior(v)
    predicted = {}
    reports = []
    views = {}
    times = []
    outcomes = {}

    def add(name, a, k, z=None):
        values = display(a, k, counts, start, size)
        outcomes[name] = values
        reports.append(
            dict(
                method=name,
                n=n,
                predicted=np.mean(z) if z is not None else np.nan,
                **{key: v.mean() for key, v in values.items()},
            )
        )

    for distance_min in range(1, 6):
        t0 = time.perf_counter()
        a, fill = distance(loc, 16, distance_min)
        times.append(
            dict(
                method=f"distance{distance_min}",
                seconds=time.perf_counter() - t0,
                filled=fill.sum(),
            )
        )
        for k in COUNTS:
            add(f"distance{distance_min}_{k}", a[:, :k], k)
        views[f"distance{distance_min}"] = a
    for mode in ("individual", "spaced", "greedy", "all", "bounded", "keep"):
        t0 = time.perf_counter()
        ids, y, h = choose(loc, hi, mass, COUNTS, mode, start=lo)
        times.append(dict(method=mode, seconds=time.perf_counter() - t0, filled=0))
        for j, k in enumerate(COUNTS):
            add(f"{mode}_{k}", ids[:, j, :k], k, y[:, j])
        predicted[mode] = y
        views[mode] = ids
    np.testing.assert_allclose(predicted["all"], predicted["bounded"], atol=1.0e-10)
    fixed = list(outcomes)
    for k in [3, 5, 8, 12]:
        y = predicted["bounded"]
        budget = assign(y, n * k)
        chosen = views["bounded"][np.arange(n), budget - 1]
        name = f"adaptive_{k}"
        add(name, chosen, budget, y[np.arange(n), budget - 1])
        views[name] = chosen
        views[name + "_count"] = budget
    table = pd.DataFrame(reports)
    print(table[table.method.str.endswith("_8")].round(5).to_string(index=False), flush=True)
    intervals = []
    for method in ["bounded_8", "keep_8", "adaptive_8", "adaptive_3", "adaptive_5", "adaptive_12"]:
        x = outcomes[method]
        for tag in [str(j) for j in range(1, 6)] + ["all"]:
            use = size == int(tag) if tag != "all" else np.ones(n, bool)
            for ref in [
                f"{k}_{method.split('_')[1]}"
                for k in (
                    "bounded",
                    "distance1",
                    "distance2",
                    "distance3",
                    "distance4",
                    "distance5",
                    "greedy",
                    "individual",
                    "keep",
                )
            ]:
                if method == ref:
                    continue
                for target in ("full", "union", "recall"):
                    change = x[target][use] - outcomes[ref][target][use]
                    d, a, b = bootstrap(change, groups[use])
                    intervals.append(
                        dict(
                            method=method,
                            baseline=ref,
                            length=tag,
                            metric=target,
                            n=use.sum(),
                            delta=d,
                            lo=a,
                            hi=b,
                            wins=(change > 0).sum(),
                            losses=(change < 0).sum(),
                        )
                    )
    mixtures = []
    for tag in ("bounded_8", "keep_8", "adaptive_8", "adaptive_3", "adaptive_5", "adaptive_12"):
        for family in ("raw", "direct", "any"):
            names = [
                k
                for k in fixed
                if family == "any"
                or (family == "raw" and k.startswith("distance1_"))
                or (family == "direct" and not k.startswith(("all_", "keep_", "bounded_")))
            ]
            for cost in ("windows", "words", "unique", "new_words"):
                for target in ("full", "union"):
                    budget = outcomes[tag][cost].mean()
                    v, a, b, t = best_mixture({k: outcomes[k] for k in names}, budget, cost, target)
                    change = (
                        outcomes[tag][target]
                        - t * outcomes[a][target]
                        - (1 - t) * outcomes[b][target]
                    )
                    d, before, h = bootstrap(change, groups)
                    mixtures.append(
                        dict(
                            method=tag,
                            controls=family,
                            cost=cost,
                            limit=budget,
                            metric=target,
                            oracle=v,
                            a=a,
                            b=b,
                            weight_a=t,
                            delta=d,
                            lo=before,
                            hi=h,
                        )
                    )
    write(cfg, reports)
    write(cfg + "_work", times)
    write(cfg + "_paired", intervals)
    write(cfg + "_hull", mixtures)
    np.savez_compressed(
        RESULTS / (cfg + ".npz"), **views, **{k + "_prediction": v for k, v in predicted.items()}
    )


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        if arg == "gather":
            gather()
        elif arg == "score":
            score()
        else:
            raise ValueError(arg)
