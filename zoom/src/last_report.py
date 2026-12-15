"""Independent service audit, evidence labels and equal-work comparisons."""

import numpy as np

from .last import RULES, Route
from .last_service import PLAIN, READERS, SHORT, TARGETS, resources
from .shelves_grade import resamples
from .vertex_score import group


def rerank(cheap, y, take):
    m = np.argsort(-cheap, kind="stable")[:take]
    return tuple(m[np.lexsort((m, -y[m]))[:8]])


def replay(scores, prices):
    # All scores are available here. Route.walk also runs the serial heap.
    if set(scores) != set(PLAIN):
        raise ValueError("Check replay readers")
    n = len(scores["word"])
    if n < 32 or any(x.shape != (n,) or not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Check book sizes")
    out = {name: (tuple(np.argsort(-scores[name], kind="stable")[:8]), n, 1) for name in PLAIN}
    for arm, m in SHORT.items():
        y = scores[resources(arm)[1]]
        out[arm] = (rerank(scores["bm"], y, m), min(n, m), 1)
    for target, label in zip(TARGETS, ("fine", "original"), strict=True):
        truth = Route(scores["word"], scores[label])
        for rule in RULES:
            step = truth.walk(8, rule, prices[target][0.05, rule])
            out[target + "_" + rule] = (step.order, step.depth, step.calls)
    return out


def evaluate(ids, m, which, original):
    if (
        ids.shape != (len(which), 8)
        or ids.dtype.kind not in "ui"
        or which.ndim != 1
        or not len(which)
        or which.dtype.kind not in "ui"
        or len(np.unique(which)) != len(which)
        or which.max() >= m.n
        or which.min() < 0
        or ids.min() < 0
        or ids.max() >= len(m.lengths)
        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
    ):
        raise ValueError("Check requested panel")
    s = np.empty((m.n, 8), int)
    s[:] = -1
    s[which] = ids
    loc = s[m.rows[m.evid]] == m.addr[:, None]

    def hit(k):
        good = np.zeros(len(m.rows), bool)
        np.logical_or.at(good, m.evid, loc[:, :k].any(1))
        return np.bincount(m.rows, weights=good, minlength=m.n)[which]

    n = hit(8)
    return dict(
        any3=hit(3) > 0,
        complete8=n == m.needed[which],
        fraction8=n / m.needed[which],
        words=m.lengths[ids].sum(1),
        order=np.all(ids == original, axis=1),
        overlap=(ids[:, :, None] == original[:, None, :]).any(axis=2).mean(1),
    )


def verify_timers(x, positions):
    if (
        x.ndim != 4
        or x.shape[0] != 2
        or x.shape[2:] != (len(READERS), 9)
        or np.any(x < 0)
        or not np.isfinite(x).all()
        or x[..., 0].min() <= 0
        or np.max(np.abs(x[..., 0] - x[..., 1:5].sum(-1))) > 1e-10
        or not np.array_equal(x[0, ..., 5:8], x[1, ..., 5:8])
        or np.any(x[..., 5:] != np.rint(x[..., 5:]))
        or np.any(x[..., 5] < 8)
        or np.any(x[..., 6] < 1)
        or np.any(x[..., 6] > x[..., 5])
    ):
        raise ValueError("Invalid clock")
    for t, i, j, arm in positions:
        if j != x[t, i, READERS.index(arm), 8]:
            raise ValueError("Order changed")


def prices(b, cost, setup, hardware):
    if set(setup) != set(PLAIN) or set(cost) != set(READERS):
        raise ValueError("Incomplete charges")
    out = []
    for arm in READERS:
        selected = resources(arm)
        mem = sum(int(setup[v]["stored"]) for v in selected)
        working = sum(int(setup[v]["resident"]) for v in selected)
        tables = bool(set(selected) & {"fine", "word", "offset"})
        common = int(hardware["atlas"]) * tables
        encoder = int(hardware["encoder"]) + int(hardware["tokenizer"]) if arm != "bm" else 0
        first = cost[arm] + (float(setup["bm"]["seconds"]) if "bm" in selected else 0.0)
        cold = sum(float(setup[v]["seconds"]) for v in selected if v != "bm")
        process = float(hardware["atlas_seconds"]) * tables + float(hardware["encoder_seconds"]) * (
            arm != "bm"
        )
        out.append(
            dict(
                book=b,
                method=arm,
                write=first,
                load=cold,
                start=process,
                stored=mem,
                arrays=working,
                model=encoder,
                atlas=common,
                all_stored=mem + encoder + common,
            )
        )
    return out


def intervals(books, all_values, draws=20000):
    metrics = ("seconds", "complete8")
    n = group(books)
    names = np.unique(n)
    if draws < 1 or set(all_values) != set(READERS):
        raise ValueError("Invalid paired sample")
    weights = resamples(np.random.default_rng(74631), "title", [1] * len(names), draws)
    means = {}
    for arm in READERS:
        for key in metrics:
            x = all_values[arm][key]
            means[arm, key] = np.array([x[n == j].mean() for j in names])
    out = []
    for family, full in zip(TARGETS, ("fine", "original"), strict=True):
        live = family + "_live"
        for key, controls in (
            ("seconds", (full, family + "_factor", family + "_once")),
            ("complete8", (full, "original", family + "_factor")),
        ):
            for item, control in enumerate(controls):
                a, b = means[live, key], means[control, key]
                if key == "seconds":
                    if a.min() <= 0:
                        raise ValueError("Zero cost")
                    y = (weights @ b) / (weights @ a)
                    estimate = b.mean() / a.mean()
                else:
                    y = weights @ (a - b)
                    estimate = (a - b).mean()
                z = 0.025 / 12
                ci = np.quantile(y, [0.025, 0.975, z, 1 - z])
                out.append(
                    dict(
                        method=live,
                        comparison=item,
                        control=control,
                        metric=key,
                        works=len(names),
                        draws=draws,
                        value=a.mean(),
                        baseline=b.mean(),
                        estimate=estimate,
                        lo=ci[0],
                        hi=ci[1],
                        lower=ci[2],
                        upper=ci[3],
                    )
                )
    return out


def aggregate(books, hop, values, clocks, charges):
    work = group(books)
    n = len(work)
    if n == 0 or len(hop) != n:
        raise ValueError("No requests")
    out = []
    per_book = []
    for arm in READERS:
        measures = values[arm]
        timed = clocks[arm]
        if timed.shape != (2, n):
            raise ValueError("Wrong number of repetitions")
        for subset, subset_idx in (("all", np.ones(n, bool)), ("four", hop == 4)):
            if not subset_idx.any():
                continue
            sizes = [np.flatnonzero(subset_idx & (work == b)) for b in np.unique(work[subset_idx])]
            for unit in ("pooled", "work"):
                cells = sizes if unit == "work" else [np.flatnonzero(subset_idx)]
                avg = {k: float(np.mean([x[t].mean() for t in cells])) for k, x in measures.items()}
                out.append(
                    dict(
                        method=arm,
                        subset=subset,
                        unit=unit,
                        n=int(subset_idx.sum()),
                        works=len(sizes),
                        **avg,
                    )
                )
        for b in np.unique(books):
            idx = np.flatnonzero(books == b)
            (row,) = [x for x in charges if x["method"] == arm and x["book"] == b]
            agg = {k: float(x[idx].mean()) for k, x in measures.items()}
            t = timed[:, idx].reshape(-1)
            per_book.append(
                {
                    **row,
                    "n": len(idx),
                    **agg,
                    "median": np.median(t),
                    "p95": np.quantile(t, 0.95),
                    "projected": row["write"] + row["load"] + 1e4 * t.mean(),
                }
            )
    system = []
    for arm in READERS:
        t = clocks[arm].reshape(-1)
        rows = [r for r in per_book if r["method"] == arm]
        cost = {
            k: sum(r[k] for r in rows) for k in ("stored", "arrays", "write", "load", "projected")
        }
        common = rows[0]["model"] + rows[0]["atlas"]
        system.append(
            dict(
                method=arm,
                books=len(rows),
                n=n,
                calls=len(t),
                total=t.sum(),
                mean=t.mean(),
                median=np.median(t),
                p95=np.quantile(t, 0.95),
                **cost,
                shared=common,
                all_stored=common + cost["stored"],
                start=rows[0]["start"],
            )
        )
    return out, per_book, system
