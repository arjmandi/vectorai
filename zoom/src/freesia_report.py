"""Replay both answer and support contrasts with the best rival reselected in every draw."""

import numpy as np

from .azalea_compare import EXTRA, SCALES, SEED, weights
from .freesia_book import LEGACY, PRIMARY
from .freesia_grade import CHANGES, METRICS, PAIRS, PATH, validate
from .guten import WIDTHS, check


def alternatives(names, chosen):
    m = "magnolia."
    former = "azalea."
    check(PRIMARY == m + chosen["policy"] and len(names) == len(set(names)) == 226)
    selected = dict(
        direct=PRIMARY.replace("integral_", "direct_"),
        tangent=PRIMARY.replace("integral_", "tangent_"),
        dev_direct=m + chosen["rival"],
        dev_tangent=m + chosen["endpoint"],
        previous=LEGACY,
        previous_direct=LEGACY.replace("joint_", "direct_"),
        prior=former + "prior__coupled",
        sentences=m + "sentences",
        unprotected=m + "unprotected",
        previous_sentences=former + "sentences",
        previous_unprotected=former + "unprotected",
        independent=PRIMARY.replace("__coupled", "__independent"),
        previous_independent=LEGACY.replace("__coupled", "__independent"),
        blank="blank",
        displaced="displaced",
    )
    ordinary = [
        v
        for v in names
        if v.startswith(("azalea.prior", "azalea.direct_", "magnolia.direct_", "magnolia.raw_"))
    ]
    previous = [
        v
        for v in names
        if (v.startswith(former) and v != former + "unprotected")
        or v.startswith((m + "direct_", m + "raw_"))
    ]
    tangent = [v for v in names if v.startswith(m + "tangent_")]
    check(len(ordinary) == 100 and len(previous) == 141 and len(tangent) == 40)

    def nested(v):
        return [k for k in v if not k.endswith("__independent")]

    combined = previous + tangent
    more = dict(
        ordinary=ordinary,
        ordinary_nested=nested(ordinary),
        previous_pool=previous,
        endpoints=combined,
        endpoints_nested=nested(combined),
        all=[v for v in names if v != PRIMARY],
    )
    for key, v in {**{k: [x] for k, x in selected.items()}, **more}.items():
        check(v and set(v).issubset(names) and PRIMARY not in v and len(set(v)) == len(v))
        yield key, v


def resample(values, names, primary, pools, metric, w):
    n = len(values)
    check(values.shape == (n, len(names), 3) and np.all(w.sum(1) == n))
    samples = (w @ values.reshape(n, -1)).reshape(len(w), len(names), 3) * (100 / (30 * n))
    mine = samples[:, names.index(primary)]
    own = np.column_stack([mine, mine.mean(1), mine.mean(1)])
    out = []
    for tag, pool in pools:
        ids = [names.index(x) for x in pool]
        check(primary not in pool and len(ids) > 0)
        best = np.full_like(own, -np.inf)
        for start in range(0, len(ids), 12):
            data = samples[:, ids[start : start + 12], :]
            best[:, :3] = np.maximum(best[:, :3], data.max(axis=1))
            best[:, 4] = np.maximum(best[:, 4], data.mean(2).max(1))
        best[:, 3] = best[:, :3].mean(1)
        p = samples[0, ids]
        choices = [pool[i] for i in p.argmax(0)] + ["varies", pool[p.mean(1).argmax()]]
        check((best[:, 4] <= best[:, 3] + 1e-10).all())
        delta = own - best
        delta[np.abs(delta) < 1e-12] = 0.0
        q = np.quantile(delta[1:], (0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4), axis=0)
        for h, level in enumerate((*SCALES, EXTRA)):
            out.append(
                dict(
                    subject=primary,
                    metric=metric,
                    against=tag,
                    methods=len(pool),
                    level=level,
                    n=n * 30 * (1 if h < 3 else 3),
                    policy=choices[h],
                    mine=own[0, h],
                    rival=best[0, h],
                    delta=delta[0, h],
                    lo=q[0, h],
                    hi=q[1, h],
                    sim_lo=q[2, h],
                    sim_hi=q[3, h],
                    positive=int((delta[1:, h] > 0).sum()),
                    seed=SEED,
                    draws=len(w) - 1,
                )
            )
    return out


def unpack(keys, v):
    return {k: x if k.endswith("f1") else int(x) for k, x in zip(keys, v, strict=True)}


def summarize(data, chosen):
    names = list(map(str, data["names"]))
    check(
        tuple(data["metrics"]) == METRICS
        and tuple(data["path_fields"]) == PATH
        and tuple(data["changes"]) == CHANGES
    )
    a, b, c = data["views"], data["transitions"], data["paths"]
    check(
        a.shape[:3] == (60, len(names), 3)
        and b.shape[:4] == (60, len(names), 2, 4)
        and c.shape[:2] == a.shape[:2]
    )
    validate(a, b, c)
    table = []
    changes = []
    paths = []
    for j, key in enumerate(names):
        for h, w in enumerate(WIDTHS):
            x = unpack(METRICS, a[:, j, h, :].sum(0))
            check(x["n"] == 1800)
            table.append(
                dict(
                    method=key,
                    width=w,
                    **x,
                    f1_pct=100 * x["f1"] / x["n"],
                    exact_pct=100 * x["em"] / x["n"],
                    support_pct=100 * x["support"] / x["n"],
                )
            )
        for h in range(2):
            for r, code in enumerate(PAIRS):
                v = unpack(CHANGES, b[:, j, h, r].sum(0))
                changes.append(
                    dict(
                        method=key,
                        start=WIDTHS[h],
                        end=WIDTHS[h + 1],
                        before=int(code[0]),
                        after=int(code[1]),
                        **v,
                    )
                )
        paths.append(dict(method=key, **unpack(PATH, c[:, j].sum(0))))
    check(paths[names.index(PRIMARY)]["nested"] == 1800 and paths[-1]["all_equal"] == 1800)
    w = weights(len(a))
    paired = []
    for metric in ("f1", "support", "em"):
        paired.extend(
            resample(
                a[:, :, :, METRICS.index(metric)],
                names,
                PRIMARY,
                alternatives(names, chosen),
                metric,
                w,
            )
        )
    return dict(summary=table, changes=changes, paths=paths, paired=paired)
