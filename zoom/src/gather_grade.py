"""Location, quality and forecast comparisons, preserving a common article resample."""

import numpy as np

from .beacon import locate, profile, require
from .beacon_stats import draws, interval
from .chime_fit import positions
from .gather import VIEWS

RAW = ("retrieval", "locator", "maxsim")
MODELS = ("bag", *VIEWS)
ALL = (*RAW, *MODELS)
DELTAS = ("top", "top3", "rank", "late_first", "hard_first", "f1", "late_f1", "hard_f1")
LOSSES = ("source", "shortfall", "paid")
ERRORS = tuple(f"{k}_{measure}" for k in LOSSES for measure in ("mse", "logloss", "bias"))
TOTALS = ("n", "late", "hard", "present", "cells", "at_source")
PANELS = ("check", "test", "adv")


def calibration(values, label, mask):
    v = np.asarray(values).reshape(len(mask), -1)
    y = np.asarray(label, float).reshape(v.shape)
    m = np.asarray(mask, bool).reshape(v.shape)
    require(
        v.shape == y.shape == m.shape and np.all((v > 0) & (v < 1)) and np.all((y >= 0) & (y <= 1)),
        "Bad probabilities",
    )
    log = -(y * np.log(v) + (1 - y) * np.log1p(-v))
    return dict(mse=((v - y) ** 2 * m).sum(1), logloss=(log * m).sum(1), bias=((v - y) * m).sum(1))


def forecast(obj, raw):
    i, j = positions(obj.y)
    replies = raw.reshape(-1, 7)
    v = obj.after(i, j, replies).reshape(-1, 8)
    ix = np.random.default_rng(42).permutation(len(i))[:100]
    require(
        np.array_equal(v.ravel()[ix], obj.after(i[ix], j[ix], replies[ix])),
        "A measured forecast used other replies",
    )
    return dict(
        source=obj.values["source"].copy(), shortfall=obj.values["shortfall"].copy(), paid=v
    )


def article_rows(panel, y, maximum, ests, source, scores, cluster):
    n = len(source)
    require(
        panel in PANELS
        and set(ests) == set(MODELS)
        and source.shape == maximum.shape == (n, 8)
        and scores.shape == (n, 8, 2)
        and cluster.shape == (n,)
        and np.isfinite(maximum).all()
        and np.all((scores >= 0) & (scores <= 1)),
        "Outcomes do not match",
    )
    i = np.arange(n)
    h = locate(y)
    late, hard = profile(y, source)
    use = source[i, h].astype(bool)
    groups = np.unique(cluster, return_inverse=True)[1]
    result = []
    p = dict(retrieval=np.broadcast_to(-np.arange(8), maximum.shape), locator=None, maxsim=maximum)
    for name in ALL:
        s = ests[name]["source"] if name in MODELS else p[name]
        if name == "locator":
            from .rank_forecast import opening

            rank = opening(y)
            # The address order intentionally lacks the separate 0.15 peak term in the free vote.
        else:
            rank = np.argsort(-s, axis=1, kind="stable")
        truth = source.astype(bool)
        j = rank[:, 0]
        matched = np.take_along_axis(truth, rank, 1)
        pos = np.where(matched.any(1), np.argmax(matched, 1) + 1, 9)
        f1 = scores[i, j, 1]
        top = matched[:, 0]
        values = dict(
            n=np.ones(n),
            late=late,
            hard=hard,
            present=truth.any(1),
            cells=np.full(n, 8),
            at_source=use,
            top=top,
            top3=pos <= 3,
            rank=pos,
            late_first=late & top,
            hard_first=hard & top,
            f1=f1,
            late_f1=f1 * late,
            hard_f1=f1 * hard,
        )
        if name in MODELS:
            for loss in LOSSES:
                r = loss == "shortfall"
                label = 1 - scores[i, h, 0] if r else truth
                mask = use if r else np.ones_like(truth)
                data = calibration(ests[name][loss], label, mask)
                values.update({loss + "_" + k: v for k, v in data.items()})
        agg = {k: np.bincount(groups, weights=v) for k, v in values.items()}
        for g in range(int(groups.max()) + 1):
            result.append(
                dict(
                    panel=panel,
                    method=name,
                    article=g,
                    **{k: agg[k][g] if k in agg else "" for k in (*TOTALS, *DELTAS, *ERRORS)},
                )
            )
    return result


def units(k):
    if k.startswith("hard_"):
        return "hard"
    if k.startswith("late_"):
        return "late"
    if k.startswith("shortfall_"):
        return "at_source"
    if k in ERRORS:
        return "cells"
    return "n"


def comparisons(records, reps=20000):
    summary = []
    changes = []
    grouped = {}
    for r in records:
        key = r["panel"], r["method"]
        article = int(r["article"])
        g = grouped.setdefault(key, {})
        require(article not in g, "Repeated article")
        g[article] = r
    require(set(grouped) == {(p, m) for p in PANELS for m in ALL}, "Incomplete record")
    for p in PANELS:
        n = len(grouped[p, ALL[0]])
        boot = draws([n], reps, seed=98521)
        stats = {}
        totals = None
        for model in ALL:
            g = grouped[p, model]
            require(set(g) == set(range(n)), "Article pairing")
            sizes = {k: np.array([g[t][k] for t in range(n)], float) for k in TOTALS}
            if totals is None:
                totals = sizes
            require(
                all(
                    np.array_equal(sizes[k], totals[k])
                    and (sizes[k] >= 0).all()
                    and (boot @ sizes[k] > 0).all()
                    for k in totals
                )
                and np.array_equal(sizes["cells"], 8 * sizes["n"]),
                "Wrong counts",
            )
            info = {k: int(v.sum()) for k, v in sizes.items()}
            scores = {}
            for k in (*DELTAS, *ERRORS):
                if k in ERRORS and model in RAW:
                    require(all(g[t][k] == "" for t in g), "Uncalibrated score")
                    info[k] = ""
                    continue
                a = np.array([g[t][k] for t in range(n)], float)
                den = sizes[units(k)]
                require(
                    np.isfinite(a).all()
                    and (
                        k.endswith("logloss")
                        or (abs(a) <= (9.0 if k == "rank" else 1.0) * den + 1e-8).all()
                    )
                    and (k.endswith("_bias") or (a >= 0).all()),
                    "Grade out of bounds",
                )
                scores[k] = (boot @ a) / (boot @ den)
                info[k] = scores[k][0]
            stats[model] = scores
            summary.append(dict(panel=p, method=model, **info))
        for model in ALL[:-1]:
            for k in stats[model]:
                result = interval(stats["field"][k] - stats[model][k])
                changes.append(dict(panel=p, reference=model, metric=k, **result))
    return summary, changes
