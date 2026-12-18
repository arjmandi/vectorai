"""Reference-only evaluation and normalized title contrasts for the containment forecast."""

import numpy as np

from .caraway_labels import in_view, visible_gold
from .caraway_stats import DRAWS, SEED, ci, cluster_boot, group_ids, ordered
from .chervil import original_spans
from .guten import check
from .sorrel_order import METHODS, TARGET, estimates

NAMES = ("crop", "exact", "contains")
BASIC = ("n", "nc", "nx", "loss", "squared", "bound", "better", "worse")
METRICS = BASIC + tuple(
    f"{k}_{j}" for k in NAMES for j in ("squared", "hit", "change", "gain", "loss")
)
TESTS = ("loss", "pooled", "crop", "exact", "contains", "crop_hit", "exact_hit", "contains_hit")
MENUS = {
    "original": [0],
    "repair": [0, 1, 2, 3, 4],
    "families": [6, 7],
    "all": [0, 1, 2, 3, 4, 6, 7],
}


def outcomes(e, t):
    units = visible_gold(t, e.ids)[0].values()
    c = np.array([b > a and in_view([(a, b)], units) for a, b in e.src[:, 3:5]], bool)
    x = np.array([original_spans(e.ids, u) in t.short for u in e.unit], bool)
    y = np.array([in_view(u, units) for u in e.unit], bool)
    check((x <= y).all() and (y <= c[e.father]).all())
    return c, x, y


def score(p, truth):
    m = len(METHODS)
    totals = np.zeros((m, len(METRICS)), "d")
    n = sum(map(len, truth))
    totals[:, :3] = [1, len(truth[0]), len(truth[1])]
    for k, (a, t) in enumerate(zip(p, truth, strict=True)):
        check(a.shape == (m, len(t)))
        if not len(t):
            continue
        loss = np.square(a - t[None]).sum(1)
        totals[:, 4] += loss
        totals[:, 5] += np.square(a - a[0]).sum(1)
        z = a.argmax(1)
        ok = t[z]
        start = len(BASIC) + 5 * k
        totals[:, start : start + 5] = np.column_stack(
            [loss, ok, z != z[0], ok & ~ok[0], ~ok & ok[0]]
        )
    totals[:, 3] = totals[:, 4] / max(1, n)
    savings = totals[0, 4] - totals[:, 4]
    check(savings[TARGET] + 1e-10 >= totals[TARGET, 5] and (savings[3:6] >= -1.0e-10).all())
    totals[:, 6] = savings > 1.0e-12
    totals[:, 7] = savings < -1.0e-12
    return totals


def build(stream, part):
    titles, seen, body = [], [], []
    for i, (e, label, known, t) in enumerate(stream):
        p = estimates(e)
        y = outcomes(e, t)
        body.append(score(p, y))
        titles.append(label)
        seen.append(known)
        if (i + 1) % 1000 == 0:
            print(part, i + 1, flush=True)
    records = np.stack(body)
    check(len(records) == (887 if part == "val" else 7830))
    panels = {part: np.ones(len(titles), bool)}
    if part == "eval":
        panels.update(familiar=np.asarray(seen, bool), other=~np.asarray(seen, bool))
    d = dict(methods=np.array(METHODS), metrics=np.array(METRICS))
    for k, idx in panels.items():
        labels = group_ids(np.asarray(titles)[idx])
        counts = np.zeros((max(labels) + 1, len(METHODS), len(METRICS)), "d")
        np.add.at(counts, labels, records[idx])
        d[k] = ordered(counts).reshape(counts.shape)
    return d


def denominator(a, b):
    return a / np.maximum(b, 1e-12)


def values(x):
    def col(k):
        return x[..., METRICS.index(k)]

    n, c, q = col("n"), col("nc"), col("nx")
    return np.stack(
        [
            denominator(col("loss"), n),
            denominator(col("squared"), c + 2 * q),
            *[denominator(col(k + "_squared"), c if i == 0 else q) for i, k in enumerate(NAMES)],
            *[100 * denominator(col(k + "_hit"), n) for k in NAMES],
        ],
        -1,
    )


def report(mode, part, d, draws=DRAWS):
    check(tuple(d["methods"]) == METHODS and tuple(d["metrics"]) == METRICS)
    x = d[part]
    size = x[:, 0, 0]
    check((size > 0).all() and (x[:, :, :3] == x[:, :1, :3]).all() and (x >= 0).all())
    point = x.sum(0)
    v = values(point)
    n, c, q = point[0, :3]
    rows = []
    for i, k in enumerate(METHODS):
        m = dict(
            mode=mode,
            part=part,
            name=k,
            titles=len(x),
            n=int(n),
            nc=int(c),
            nx=int(q),
            better=int(point[i, 6]),
            worse=int(point[i, 7]),
            squared=point[i, 4],
            displacement=point[i, 5],
            savings=point[0, 4] - point[i, 4],
        )
        m.update(dict(zip(TESTS, v[i], strict=True)))
        for key in NAMES:
            for t in ("change", "gain", "loss"):
                name = key + "_" + t
                m[name] = int(point[i, METRICS.index(name)])
        rows.append(m)
    trial = values(cluster_boot(x, size, draws=draws))
    pair = []
    for j, key in enumerate(TESTS):
        sign = 1 if key.endswith("_hit") else -1
        for group, options in MENUS.items():
            ref = options[int(np.argmax(v[options, j] * sign))]
            diff = sign * trial[:, TARGET, j] - (sign * trial[:, options, j]).max(1)
            main, other = v[TARGET, j], v[ref, j]
            pair.append(
                dict(
                    mode=mode,
                    part=part,
                    n=int(n),
                    titles=len(x),
                    metric=key,
                    against=group,
                    leader=METHODS[ref],
                    mine=main,
                    rival=other,
                    gain=sign * (main - other),
                    **ci(diff, len(TESTS)),
                    seed=SEED,
                    draws=draws,
                )
            )
    return rows, pair
