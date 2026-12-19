"""Control word space, price jumps and isolate the costs of navigating the field."""

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .gallery_data import FEES, RULES, limits
from .gallery_grade import SAVED, loaded
from .window_address import SCALE
from .window_results import draws, join


def scope(y):
    possible = y["eligible"]
    yield "primary", possible
    yield "all", np.ones_like(possible)
    for k in range(1, 5):
        yield str(k), possible & (y["counts"] == k)


def coverage(x, y):
    fee = np.asarray(FEES)
    cap = limits()
    records = []
    effects = []
    layout = []
    for group, mask in scope(y):
        title = y["book"][mask]
        books = np.unique(title)
        reps = draws(len(books)) / len(books)
        meta = dict(group=group, n=len(title), books=len(books))
        need = y["counts"][mask, None]
        for k in range(4):
            single = y["best_windows"][mask, k]
            words = y["min_words"][mask, k]
            for i, w in enumerate(cap):
                matched = single[:, i] == need[:, 0]
                enough = y["min_words"][mask] <= w
                doable = (y["min_words"][mask] > 0) & enough
                minimum = np.where(doable.any(1), doable.argmax(1) + 1, 5)
                layout.append(
                    dict(
                        **meta,
                        runs=k + 1,
                        limit=w,
                        complete=join(title, matched).mean(),
                        fraction=join(title, single[:, i] / need[:, 0]).mean(),
                        micro=matched.mean(),
                        gained=(minimum == k + 1).sum(),
                        too_long=(minimum == 5).sum(),
                        median_words=np.median(words[words >= 0]),
                        mean_words=words[words >= 0].mean(),
                        mean_required=y["min_pieces"][mask & (y["min_pieces"] >= 0)].mean(),
                    )
                )
        for j, h in enumerate(fee):
            ceiling = y["best_linked"][mask, j]
            methods = (*RULES, "single", "ceiling")
            a = y["scores"][mask, j]
            q = np.concatenate([a, y["single"][mask, None], ceiling[:, None]], axis=1)
            measures = {"fraction": q / need[:, None], "complete": q == need[:, None], "any": q > 0}
            mx = x["upper"][mask, j, None]
            grades = x["gain"][mask, j]
            extra = dict(
                words=x["words"][mask, j],
                runs=x["runs"][mask, j],
                paid=x["paid"][mask, j],
                filled=x["paid"][mask, j] / cap,
                model=grades / SCALE,
                bound=(mx - grades) / SCALE,
                empty=x["words"][mask, j] == 0,
            )

            def agg(t):
                return np.concatenate([t, t.mean(-1, keepdims=True)], axis=-1)

            avg = {key: join(title, agg(val)) for key, val in {**measures, **extra}.items()}
            micro = {key: agg(val).mean(0) for key, val in measures.items()}
            for i, w in enumerate([*cap, 0]):
                for k, rule in enumerate(methods):
                    est = {
                        key: v[:, k, i].mean() if k < v.shape[1] else "" for key, v in avg.items()
                    }
                    m = {f"micro_{key}": v[k, i] for key, v in micro.items()}
                    records.append(dict(**meta, fee=h, limit=w, method=rule, **est, **m))
                for chosen in ("price", "fill", "bridge"):
                    for alt in methods:
                        if chosen == alt:
                            continue
                        for metric in ("fraction", "complete", "model", "runs"):
                            u = avg[metric]
                            if methods.index(alt) >= u.shape[1]:
                                continue
                            delta = u[:, methods.index(chosen), i] - u[:, methods.index(alt), i]
                            lo, hi = np.quantile(reps @ delta, [0.025, 0.975])
                            effects.append(
                                dict(
                                    **meta,
                                    fee=h,
                                    limit=w,
                                    metric=metric,
                                    method=chosen,
                                    control=alt,
                                    delta=delta.mean(),
                                    lo=lo,
                                    hi=hi,
                                    up=(delta > 1e-14).sum(),
                                    down=(delta < -1e-14).sum(),
                                )
                            )
    write("gallery_evidence", records)
    write("gallery_effect", effects)
    write("gallery_space", layout)
    old = y["old"]
    new = y["scores"][:, 0, RULES.index("short")]
    print(
        "evidence",
        len(records),
        len(effects),
        len(layout),
        "zero-price baseline deviations",
        (old != new).sum(),
        flush=True,
    )


def timing():
    def read(name):
        return pd.read_csv(RESULTS / f"gallery_{name}_books.csv")

    graph = read("timer")
    grid = read("grid")
    numeric = read("flow")
    records = []
    flows = []
    for (fee, n), frame in grid.assign(depth=np.where(grid.every == 1, 0, grid.grid)).groupby(
        ["fee", "depth"]
    ):
        if len(frame) != 1953:
            raise ArithmeticError("Unexpected number of requests")
        cols = ["direct", "lookup", "total", "sort", "path"]
        b = frame.groupby("book")[cols].sum()
        w = draws(len(b))
        ratio = w @ b.direct.to_numpy() / (w @ b.total.to_numpy())
        lo, hi = np.quantile(ratio, [0.025, 0.975])
        rows = graph[graph.fee == fee]
        records.append(
            dict(
                fee=fee,
                grid=n,
                n=len(frame),
                books=len(b),
                positions=frame.n.sum(),
                groups=rows.groups.mean(),
                retained=rows.retained.mean(),
                formation=rows.form.sum() / 1e9,
                decisions=frame.comparisons.sum(),
                **{k: frame[k].sum() / 1e9 for k in cols},
                speed=frame.direct.sum() / frame.total.sum(),
                lo=lo,
                hi=hi,
                wins=(frame.direct > frame.total).sum(),
            )
        )
    for k, g in numeric.groupby("steps"):
        flows.append(
            dict(
                steps=k,
                n=len(g),
                seconds=g.elapsed.sum() / 1e9,
                maximum=g.maximum.max(),
                mae=g.mae.mean(),
                relative=g.relative.max(),
                bound=g.radius.mean(),
                outside=g.raw_outside.sum(),
                violations=g.outside.sum(),
                gap=g.gap.mean(),
                decisions=g.decisions.sum(),
                changed=g.changed.sum(),
                ties=g.tied.sum(),
                others=(g.changed - g.tied).sum(),
                uncertain=g.uncertain.sum(),
            )
        )
    write("gallery_calls", records)
    write("gallery_approximation", flows)
    print("verified", len(grid), grid.comparisons.sum(), len(flows), flush=True)


if __name__ == "__main__":
    with np.load(SAVED) as source:
        coverage(loaded(), dict(source))
    timing()
