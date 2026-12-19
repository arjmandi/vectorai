"""Whole-book score uncertainty, including controls that can replace earlier words."""

from functools import lru_cache

import numpy as np

from .azalea_compare import DRAWS, SEED, weights
from .freesia_book import LEGACY, PRIMARY
from .guten import WIDTHS, check
from .poppy_decision import designs, labels
from .poppy_evaluation import CHANGE, OUTPUT

TESTS = ("48", "112", "224", "mean", "fixed_mean")
DIRECT = {"tilt": "vote", "slope": "vote", "combined": "step", "walk": "step"}
QUANTILES = tuple(v for k in (1, 4, 8) for v in (0.025 / k, 1 - 0.025 / k))


def summarize(split, config, x, y):
    names = labels(config)
    rates = x.sum(0)
    flags = y.sum(0)
    n = len(x) * 30
    rows = []
    for j, key in enumerate(names):
        base = dict(split=split, method=key, family=config[j].family, mode=config[j].mode, n=n)
        stats = dict(zip(CHANGE, flags[j], strict=True))
        for h, width in enumerate(WIDTHS):
            m = dict(zip(OUTPUT, rates[j, h], strict=True))
            rows.append(
                dict(
                    **base,
                    width=width,
                    f1_pct=m["f1"] * (100.0 / n),
                    hit_pct=m["hit"] * (100.0 / n),
                    em_pct=m["em"] * (100.0 / n),
                    **m,
                    **stats,
                )
            )
    return rows


def comparisons(config, selected):
    masks = designs(config)
    names = labels(config)
    lookup = {(row["kind"], row["goal"]): int(row["index"]) for row in selected}
    for r in selected:
        k = int(r["index"])
        c = config[k]
        goal = r["goal"]
        check(c.mode == "nested" and names[k] == r["name"] and masks[r["kind"]][k])
        groups = {
            tag: tuple(int(j) for j in np.flatnonzero(masks[tag]))
            for tag in ("earlier", "previous_nested", "native")
        }
        if r["kind"] == "field":
            for tag in ("direct", "direct_nested", "learned", "learned_nested"):
                groups[tag] = tuple(int(j) for j in np.flatnonzero(masks[tag]))
            groups["selected_direct"] = (lookup["direct", goal],)
            for tag, sub in (
                ("matched", DIRECT[c.family]),
                ("binned", "bins"),
                ("shuffled", "shuffle"),
                ("same_step", "step"),
            ):
                groups[tag] = (names.index(c.tag.replace(c.family + "_", sub + "_", 1)),)
            groups["any_other"] = tuple(j for j in range(len(names)) if j != k)
        groups["former"] = (names.index(PRIMARY),)
        groups["legacy"] = (names.index(LEGACY),)
        if c.family == "old":
            alt = c.name.split("__")[0] + "__independent"
        else:
            alt = c.name + "__free"
        groups["independent"] = (names.index(alt),)
        for tag, options in groups.items():
            if k in options:
                check(r["kind"] == "direct")
                options = tuple(j for j in options if j != k)
                if not options:
                    continue
                tag += "_other"
            check(len(options) == len(set(options)) > 0)
            yield r["kind"], goal, k, tag, options


def maximum(data, ids, step=12):
    # Dimension order is (methods, draws, widths). Avoid a copy of the full bank.
    check(data.ndim == 3 and data.shape[2] == 3 and len(ids) > 0)
    best = np.full((data.shape[1], 5), -np.inf)
    for start in range(0, len(ids), step):
        v = data[list(ids[start : start + step])]
        best[:, :3] = np.maximum(best[:, :3], v.max(0))
        best[:, 4] = np.maximum(best[:, 4], v.mean(2).max(0))
    best[:, 3] = best[:, :3].mean(1)
    check((best[:, 4] <= best[:, 3] + 1.0e-10).all() and np.isfinite(best).all())
    return best


def paired(config, x, selected, metric):
    check(x.shape == (60, len(config), 3))
    n = 1800
    names = labels(config)
    w = weights(len(x)).astype("d") * (100.0 / n)
    data = (x.transpose(1, 2, 0) @ w.T).transpose(0, 2, 1).copy()
    check(data.shape == (len(names), DRAWS + 1, 3))

    @lru_cache(maxsize=36)
    def leader(ids):
        a = data[list(ids), 0, :]
        winners = [names[ids[j]] for j in a.argmax(0)] + ["varies", names[ids[a.mean(1).argmax()]]]
        return maximum(data, ids), winners

    rows = []
    for kind, goal, k, tag, ids in comparisons(config, selected):
        own, _ = leader((k,))
        rival, winner = leader(ids)
        d = own - rival
        d[abs(d) < 1.0e-11] = 0.0
        limits = np.quantile(d[1:], QUANTILES, axis=0)
        for j, t in enumerate(TESTS):
            rows.append(
                dict(
                    kind=kind,
                    goal=goal,
                    subject=names[k],
                    metric=metric,
                    against=tag,
                    competitors=len(ids),
                    level=t,
                    n=n * (3 if j >= 3 else 1),
                    best=winner[j],
                    mine=own[0, j],
                    rival=rival[0, j],
                    delta=d[0, j],
                    lo=limits[0, j],
                    hi=limits[1, j],
                    sim_lo=limits[2, j],
                    sim_hi=limits[3, j],
                    joint_lo=limits[4, j],
                    joint_hi=limits[5, j],
                    positive=(d[1:, j] > 0).sum(),
                    draws=DRAWS,
                    seed=SEED,
                )
            )
    leader.cache_clear()
    return rows
