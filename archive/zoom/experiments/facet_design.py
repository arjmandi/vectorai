"""Write a local question design for each title without opening the evaluation keys."""

import sys
import time

import numpy as np

from src.facet_index import novel_order, panel, source_properties
from src.facets import solve

from .common import write
from .hop_data import titles
from .hop_fit import gather
from .topic_rank import descriptors
from .volume_data import BASE, full

CACHE = BASE / "facets"
WIDTH = 192
TEMPS = (0.25, 0.06)


def message(solution, k, prior, t):
    mean = solution.p @ k
    first = prior @ k
    weight = np.ones(k.shape[1]) / k.shape[1]
    pressure = k @ (weight / mean)
    shift = k @ (weight / first)
    independent = k.mean(1)
    return (
        np.stack([solution.start, np.log(prior) + shift / t, shift, shift - independent], 1),
        np.stack(
            [
                solution.p,
                np.log(prior) + pressure / t,
                pressure,
                pressure - shift,
                pressure - independent,
            ],
            1,
        ),
    )


def one(s, tok, sizes):
    data = panel(s, tok, sizes, WIDTH)
    p, k = data.prior, data.kernel
    w = np.ones(k.shape[1])
    out = dict(
        ids=data.ids,
        raw=data.raw,
        adjusted=data.adjusted,
        level=data.features,
        prior=p,
        kernel=k,
        novel=data.ids[novel_order(p, k, 32, weight=0.85)],
        logarithmic=data.ids[novel_order(p, k, 32, weight=0.85, greedy="gain")],
    )
    a, b = [], []
    gaps = []
    steps = []
    for t in TEMPS:
        result = solve(k, p, w, temp=t)
        gaps.append(result.gap)
        steps.append(result.iters)
        x, y = message(result, k, p, t)
        a.append(x)
        b.append(y)
    out.update(
        once=np.column_stack(a).astype("f"),
        joint=np.column_stack(b).astype("f"),
        gap=gaps,
        steps=steps,
    )
    return out


def design(j):
    d = full(j)
    t0 = time.perf_counter()
    keys = (
        "bm",
        "stem",
        "tfidf",
        "summed",
        "count",
        "rare",
        "binary",
        "characters",
        "bigrams",
        "dense",
        "raw",
        "late",
        "mixed",
    )
    with np.load(BASE / f"scores-{j}.npz") as f:
        x = {name: f[name] for name in keys}
    with np.load(BASE / f"colbert-{j}.npz") as f:
        tokens = f["tokens"]
        sizes = f["doclength"]
    loaded = time.perf_counter() - t0
    z = source_properties(d["docs"])
    compiled = time.perf_counter() - t0 - loaded
    table = []
    for i in range(len(d["questions"])):
        s = np.stack([x[name][i] for name in ("bm", "dense", "late", "tfidf")], axis=1)
        table.append(one(s, tokens[i], sizes))
    records = {name: np.stack([a[name] for a in table]) for name in table[0]}
    idx = records["ids"]
    prepared = time.perf_counter() - t0 - loaded - compiled
    records["base"] = descriptors(d, x, idx, "mixed", tokens)
    records["book"] = z[idx]
    with np.load(BASE / f"topic-mixed-{j}.npz") as f:
        records["topic"] = gather(f["features"], idx).astype("f")
    if not all(np.isfinite(v).all() for v in records.values()):
        raise ValueError(f"Bad inputs on title {j}")
    path = CACHE / f"panel-{j}.npz"
    tmp = path.with_suffix(".temporary.npz")
    np.savez(
        tmp,
        **records,
        loaded=loaded,
        compiled=compiled,
        prepared=prepared,
        elapsed=time.perf_counter() - t0,
    )
    tmp.replace(path)


def load(j, keys):
    with np.load(CACHE / f"panel-{j}.npz") as f:
        return {key: f[key] for key in keys}


def build(js):
    CACHE.mkdir(parents=True, exist_ok=True)
    stats = []
    for j in js:
        path = CACHE / f"panel-{j}.npz"
        if not path.exists():
            design(j)
        with np.load(path) as f:
            stats.append(
                dict(
                    book=j,
                    n=len(f["ids"]),
                    bytes=path.stat().st_size,
                    rms=float(np.square(f["gap"]).mean() ** 0.5),
                    worst=float(f["gap"].max()),
                    steps=float(f["steps"].mean()),
                    most=int(f["steps"].max()),
                    **{key: float(f[key]) for key in ("loaded", "compiled", "prepared", "elapsed")},
                )
            )
        print(j, stats[-1]["n"], round(stats[-1]["elapsed"], 2), stats[-1]["worst"], flush=True)
        if len(js) == 44:
            write("facet_construction", stats)


if __name__ == "__main__":
    build(list(map(int, sys.argv[1:])) or titles("all"))
