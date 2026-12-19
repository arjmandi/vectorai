"""Independent grading, charged words, and displays given an oracle."""

import numpy as np

from .elastic import valid
from .transfer_display import NAMES, three_levels

SCHEDULES = {"multirc": (32, 64, 128), "cuad": (48, 112, 224)}
PRIMARY = {"multirc": "both", "cuad": "cuad"}
FOCUS = (("coverage", "fixed"), ("hit", "fixed"), ("coverage", "elastic"), ("coverage", "direct"))
RATIOS = {
    "coverage": ("views", "screens"),
    "hit": ("hits", "positives"),
    "blank": ("empty", "positives"),
    "touch": ("touched", "positives"),
    "many": ("multiple_views", "multiple_screens"),
    "many_hit": ("multiple_hits", "multiple"),
    "single": ("single_views", "single_screens"),
    "small": ("first", "positives"),
    "medium": ("middle", "positives"),
    "large": ("last", "positives"),
    "silence": ("silent_words", "total_words"),
    "mean_words": ("total_words", "requests"),
    "recall": ("span_mass", "screens"),
    "lost": ("lost_views", "screens"),
    "new": ("new_views", "screens"),
    "hit_lost": ("lost_hits", "positives"),
    "hit_new": ("new_hits", "positives"),
}


def upper(requirement, budget, limit):
    feasible = np.sort(requirement[(requirement <= limit) & (requirement > 0)])
    return int(np.sum(np.cumsum(feasible, dtype=np.int64) <= budget))


def grade(cost, key, views, bill, caps):
    n = len(cost)
    m = key.marked(n)
    mass = cost @ m
    pos = mass > 0
    count = np.array([len(z) for z in key.spans])
    many = count > 1
    d = len(count)
    hard = three_levels(caps, d)
    if not np.array_equal(count > 0, pos):
        raise ValueError("Check annotation coverage")
    base = views["fixed"]
    first = key.hits(base[0])
    fixed = (base | ~m).all(1) & pos
    ceiling = np.array([upper(mass, b, 4 * c) for b, c in zip(bill, caps, strict=True)])
    fixed_ceiling = ((mass <= hard) & pos).sum(1)
    if not np.array_equal(bill, valid(base, cost, hard.sum(1), hard).sum(1)):
        raise ValueError("Wrong baseline bill")
    rows = []
    for name in NAMES:
        sets = views[name]
        use = valid(sets, cost, bill, hard if name == "fixed" else 4 * hard)
        complete = (sets | ~m).all(1) & pos
        hit = key.hits(sets)
        touch = (sets[0] & m).any(0)
        empty = ~sets[0].any(0)
        if (
            (complete & ~hit).any()
            or (hit[0] & ~touch).any()
            or (complete.sum(1) > ceiling).any()
            or (name == "fixed" and (complete.sum(1) > fixed_ceiling).any())
            or (name in ("protected", "reserve", "direct") and (empty & base[0].any(0)).any())
        ):
            raise ArithmeticError("Inconsistent views")
        covered = (sets & m).sum(1) / np.maximum(m.sum(0), 1)
        rows.append(
            dict(
                rule=name,
                questions=d,
                requests=3 * d,
                positives=pos.sum(),
                screens=3 * pos.sum(),
                views=complete.sum(),
                first=complete[0].sum(),
                middle=complete[1].sum(),
                last=complete[2].sum(),
                gained_first=(complete[0] & ~fixed[0]).sum(),
                dropped_first=(fixed[0] & ~complete[0]).sum(),
                hits=hit[0].sum(),
                touched=touch.sum(),
                empty=(empty & pos).sum(),
                failed=(~empty & pos & ~hit[0]).sum(),
                multiple=many.sum(),
                multiple_views=complete[:, many].sum(),
                multiple_hits=hit[0, many].sum(),
                multiple_screens=3 * many.sum(),
                single_views=complete[:, ~many].sum(),
                single_screens=3 * (pos & ~many).sum(),
                lost_views=(~complete & fixed).sum(),
                new_views=(complete & ~fixed).sum(),
                lost_hits=(~hit[0] & first).sum(),
                new_hits=(hit[0] & ~first).sum(),
                total_words=use.sum(),
                small_words=use[0].sum(),
                medium_words=use[1].sum(),
                large_words=use[2].sum(),
                silent_words=use[:, ~pos].sum(),
                first_silent_words=use[0, ~pos].sum(),
                span_mass=covered.sum(),
                fixed_upper=fixed_ceiling.sum(),
                fixed_first_upper=fixed_ceiling[0],
                flexible_upper=ceiling.sum(),
                flexible_first_upper=ceiling[0],
                blank_all=empty.sum(),
            )
        )
    return rows


def resample(n, seed, reps=10000):
    if n < 1:
        raise ValueError("No documents")
    boot = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=reps)
    return np.vstack((np.ones(n), boot))


def aggregate(data, weights, primary):
    """Ratios of sums for the original sample and each paired document draw."""
    if len(data) != weights.shape[1] or not np.all(weights[0] == 1):
        raise ValueError("Incompatible document weights")
    fields = [k for k in data[0][0] if k != "rule"]
    if any(tuple(r["rule"] for r in group) != NAMES for group in data):
        raise ValueError("Unpaired method order")
    a = np.array([[[r[k] for k in fields] for r in group] for group in data], float)
    draws = (weights @ a.reshape(len(data), -1)).reshape(len(weights), len(NAMES), len(fields))
    sums = dict(zip(fields, np.moveaxis(draws, 2, 0), strict=True))
    metrics = {}
    for key, (num, den) in RATIOS.items():
        metrics[key] = np.divide(
            sums[num], sums[den], out=np.full_like(sums[num], np.nan), where=sums[den] > 0
        )
    rows, differences = [], []
    main = NAMES.index("protected")
    for j, name in enumerate(NAMES):
        r = {k: v[0, j] for k, v in (sums | metrics).items()}
        rows.append(dict(rule=name, docs=len(data), **r))
        if j == main:
            continue
        for key, v in metrics.items():
            delta = v[:, main] - v[:, j]
            valid = delta[1:][np.isfinite(delta[1:])]
            level = primary and (key, name) in FOCUS
            q = 0.025 / 8 if level else 0.025
            conf = (
                np.quantile(valid, [q, 1 - q, 0.025, 0.975]) if len(valid) else np.full(4, np.nan)
            )
            differences.append(
                dict(
                    control=name,
                    metric=key,
                    primary=level,
                    value=v[0, main],
                    base=v[0, j],
                    change=delta[0],
                    low=conf[0],
                    high=conf[1],
                    nominal_low=conf[2],
                    nominal_high=conf[3],
                    valid=len(valid),
                )
            )
    return rows, differences
