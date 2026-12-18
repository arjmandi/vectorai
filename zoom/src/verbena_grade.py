"""Answer and quotation quality, independent of the order or number of observations."""

import numpy as np

from .azalea_compare import DRAWS, SEED, maxima, weights
from .freesia_book import LEGACY, PRIMARY
from .guten import WIDTHS, check
from .poppy_decision import designs, labels
from .poppy_evaluation import CHANGE, OUTPUT, evaluate
from .verbena_cost import CONDITIONS
from .verbena_order import READERS, TARGETS

FOCUS = tuple(a + "_" + b for a in TARGETS for b in READERS) + (LEGACY, PRIMARY)
OTHER = tuple("consensus_" + m + "_" + k + "__nested" for k in TARGETS for m in ("f1", "same"))


def aggregate(layout, y, points, earlier, flags):
    m = len(flags)
    x = points.reshape(m, len(FOCUS) - 2, 3).astype("i")
    check(x.shape[0] == len(earlier[1]) and flags.shape[1] == len(CONDITIONS))
    methods = labels(earlier[0])
    choices = np.concatenate(
        (x, earlier[1][:, [methods.index(k) for k in (LEGACY, PRIMARY)]]), axis=1
    )
    check(
        choices.shape == (m, len(FOCUS), 3)
        and np.all(choices >= 0)
        and np.all(choices < layout.sizes[:, None, :])
    )
    for block, edges in zip(choices, layout.links(), strict=True):
        check(all(np.all(e[block[:, h], block[:, h + 1]]) for h, e in enumerate(edges)))
    values = y[choices + layout.start[:, None, :]]
    totals = []
    moves = []
    for keep in flags.T:
        data = values[keep]
        quality, paths = evaluate(
            data,
            OUTPUT + ("answer",),
            np.zeros((*data.shape[:2], 2), "i"),
            np.ones(len(FOCUS), bool),
        )
        totals.append(quality)
        moves.append(paths)
    compare = earlier[1][:, [methods.index(k) for k in OTHER]]
    diff = x[:, [1, 2, 4, 5]] != compare
    audit = np.column_stack([diff.any(2).sum(0), diff.sum(0)])
    return np.stack(totals), np.stack(moves), audit


def summarize(quality, records, n):
    rows = []
    for z, group in enumerate(CONDITIONS):
        size = n[:, z].sum()
        check(size > 0)
        a = quality[:, z].sum(0)
        v = records[:, z].sum(0)
        for j, k in enumerate(FOCUS):
            check(v[j, CHANGE.index("retained")] == size and v[j, CHANGE.index("lost")] == 0)
            for h, b in enumerate(WIDTHS):
                data = dict(zip(OUTPUT, a[j, h], strict=True))
                rows.append(
                    dict(
                        group=group,
                        method=k,
                        width=b,
                        n=size,
                        f1_pct=data["f1"] * 100 / size,
                        hit_pct=data["hit"] * 100 / size,
                        **data,
                        **dict(zip(CHANGE, v[j], strict=True)),
                    )
                )
    return rows


def compare(quality, rivals, config):
    w = weights(len(quality))
    masks = designs(config)
    names = labels(config)
    check(rivals.shape == (60, len(names), 3, len(OUTPUT)))
    check(quality.shape == (60, len(CONDITIONS), len(FOCUS), 3, len(OUTPUT)))
    for k in (LEGACY, PRIMARY):
        check(np.allclose(quality[:, 0, FOCUS.index(k)], rivals[:, names.index(k)]))
    rows = []
    for col, metric in enumerate(("f1", "hit", "em")):
        pool = {}
        for tag in ("earlier", "previous_nested", "direct", "direct_nested", "learned", "all"):
            mask = np.ones(len(names), bool) if tag == "all" else masks[tag]
            pool[tag] = (int(mask.sum()), maxima(w, rivals[..., col][:, mask]))
        for target in TARGETS:
            key = target + "_exact"
            i = FOCUS.index(key)
            a = maxima(w, quality[:, 0, i : i + 1, :, col])
            others = dict(pool)
            for tag in (target + "_uncut", target + "_majority", PRIMARY, LEGACY):
                j = FOCUS.index(tag)
                others[tag] = (1, maxima(w, quality[:, 0, j : j + 1, :, col]))
            for tag, (count, top) in others.items():
                delta = 100 * (a - top) / 1800
                limits = np.quantile(delta[1:], (0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4), axis=0)
                for h, level in enumerate(("48", "112", "224", "mean", "fixed_mean")):
                    rows.append(
                        dict(
                            method=key,
                            metric=metric,
                            against=tag,
                            level=level,
                            methods=count,
                            n=1800,
                            mine=a[0, h] * 100 / 1800,
                            rival=top[0, h] * 100 / 1800,
                            delta=delta[0, h],
                            lo=limits[0, h],
                            hi=limits[1, h],
                            sim_lo=limits[2, h],
                            sim_hi=limits[3, h],
                            draws=DRAWS,
                            seed=SEED,
                        )
                    )
    return rows
