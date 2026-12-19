"""Same-work and quality-floor comparisons for fixed early exits and a stronger final reader."""

import numpy as np

from .pair_fallback import POLICY, read
from .pair_release import PRIMARY, RELEASE, REPS, require
from .pair_release_report import limits

PRICES = (0.0, 0.02, 0.08, 0.2, 0.5, 1.0)
ARMS = (PRIMARY, "gap_10")
ENDS = (RELEASE, "beam2")
MEASURES = ("exact", "set_f1")


def transform(y):
    """Two correct titles give one unit of exact reward and one unit of F1."""
    require(y.dtype.kind in "iu" and np.all((y >= 0) & (y <= 2)))
    return np.stack((y == 2, y / 2.0), axis=-1)


def hull(lex, best, final, cost, small_price):
    """Upper quality hull at no greater mean work, maximizing each metric separately."""
    require(0 <= small_price <= 1 and (cost >= 0).all())
    weight = np.clip(cost[..., None], 0, 1)
    raw = lex + (final - lex) * weight
    a = 1 if small_price == 0 else np.minimum(weight / small_price, 1)
    middle = lex + (best - lex) * a
    t = 0 if small_price == 1 else np.clip((weight - small_price) / (1 - small_price), 0, 1)
    high = np.where(weight >= small_price, best + (final - best) * t, lex)
    return np.maximum.reduce([lex, raw, middle, high])


def required(best, final, tolerance):
    """Optimistic lower bound. Let each metric use the strongest cheap fixed policy."""
    gap = final - best
    return np.max(
        np.where(gap > 1e-13, 1 - tolerance / np.maximum(gap, 1e-13), 0).clip(0, 1), axis=1
    )


def peak(weights, events, marks):
    """Evaluate every constant nonnegative weight, even very short optimum intervals."""
    if not len(events):
        return weights @ marks[:, 0, :], np.zeros((len(weights), 2), dtype=int)
    ids, q, before, after = events.T
    sides = np.r_[0, np.flatnonzero(ids[:-1] != ids[1:]) + 1]
    require(np.array_equal(ids[sides], np.arange(len(sides))))
    delta = marks[q, after] - marks[q, before]
    initial = weights @ marks[:, 0, :]
    best = initial.copy()
    positions = []
    for j in (0, 1):
        steps = weights[:, q] * delta[:, j][None, :]
        increments = np.add.reduceat(steps, sides, axis=1)
        relative = np.cumsum(increments, axis=1)
        top = relative.max(axis=1)
        best[:, j] += np.maximum(0, top)
        positions.append(np.where(top > 0, 1 + np.argmax(relative, axis=1), 0))
    return best, np.stack(positions, axis=1)


def weights(group, seed, reps=REPS, block=128):
    """Common paired counts for every arm including control reselection."""
    _, idx = np.unique(group, return_inverse=True)
    m = int(idx.max() + 1)
    rng = np.random.default_rng(seed)
    yield np.ones((1, len(group)), dtype=float)
    for i in range(0, reps, block):
        k = min(block, reps - i)
        x = rng.integers(m, size=(k, m), dtype=np.int32)
        row = (np.arange(k, dtype="i") * m)[:, None]
        count = np.bincount((row + x).ravel(), minlength=k * m).reshape(k, m)
        yield count[:, idx].astype(float)


def present(group, d, a, labels):
    width, pick, stage = read(group, d, "width pick stage")
    methods = list(a["methods"])
    actual = a[group + "_correct"]
    require(actual.shape == (len(methods) + 1, len(width)))
    forced = width == 1
    outside = a[group + "_initial"] < 2
    require(not (outside & forced).any() and np.all(labels[forced, 0] == 2))
    fixed = {RELEASE: actual[-1], "beam2": actual[methods.index("beam2")]}
    chosen = labels[np.arange(len(width)), pick]
    tab, stages = [], []
    scores = {"lex": labels[:, 0], **fixed}
    for j, k in enumerate(POLICY):
        early = stage[j] != 3
        base = actual[methods.index(k)]
        require(np.array_equal(base[early], chosen[j, early]))
        cheap = np.isin(stage[j], (2, 3)) & (not k.startswith("first_"))
        delegated = ~early
        for end, y in fixed.items():
            output = np.where(delegated, y, chosen[j])
            require(np.array_equal(y[forced], chosen[j, forced]))
            adopted = output == 2
            good = y == 2
            tab.append(
                dict(
                    group=group,
                    rule=k,
                    final=end,
                    n=len(y),
                    nontrivial=(~forced).sum(),
                    forced=forced.sum(),
                    lexical=(stage[j] == 1).sum(),
                    small=(stage[j] == 2).sum(),
                    bought=cheap.sum(),
                    delegated=delegated.sum(),
                    calls_ratio=(~forced).sum() / max(delegated.sum(), 1),
                    early_incorrect=np.sum(~adopted & early),
                    wins=(adopted & ~good).sum(),
                    losses=(good & ~adopted).sum(),
                    correct=adopted.sum(),
                    em=100 * adopted.mean(),
                    set_f1=50 * output.mean(),
                    final_correct=good.sum(),
                    offlist=outside.sum(),
                    offlist_correct=adopted[outside].sum(),
                    offlist_final=good[outside].sum(),
                    historic=(base == 2).sum(),
                )
            )
            if k in ARMS:
                scores[end + "." + k] = output
                scores["historical." + k] = base
                if end == RELEASE:
                    stages.extend((delegated, cheap))
    return tab, scores, np.stack(stages, axis=1).astype(float), ~forced, outside


def resample(group, d, a, labels, records, work, trivial_free, outside):
    shifts, one, pure = read(group, d, "events at_one pure")
    marks = transform(labels)
    n = len(marks)
    scores = {name: transform(y) for name, y in records.items()}
    for k, i in (("unit", one), ("small", pure)):
        scores[k] = marks[np.arange(n), i]
    matrix = np.stack(list(scores.values()), axis=1)
    base = matrix.reshape(n, -1)
    arr = []
    meta = []
    for w in weights(a[group + "_cluster"], 93810 if group == "test" else 47413):
        all_n = w.sum(1)
        active = w @ trivial_free.astype(float)
        tail_w = w * outside
        tail_n = tail_w.sum(1)
        require((active > 0).all() and (tail_n > 0).all())
        observed = (w @ base / all_n[:, None]).reshape(len(w), -1, 2)
        hard = (tail_w @ base / tail_n[:, None]).reshape(len(w), -1, 2)
        max_q, index = peak(w, shifts, marks)
        best = max_q / all_n[:, None]
        if not meta:
            meta.extend(index[0].tolist())
        # All cheap policies have zero exact off-list. Even grant the best
        # of the four cheap proposals separately on each hard question.
        oracle_tail = tail_w @ marks.max(axis=1) / tail_n[:, None]
        require(np.all(oracle_tail[:, 0] == 0))
        eq = w @ work / active[:, None]
        require(np.all(eq >= 0) and np.all(eq <= 1))
        arr.append((observed, hard, best, oracle_tail, eq))
    values, tail, lead, bound, clock = [np.concatenate(items) for items in zip(*arr, strict=True)]
    names = list(scores)
    require(len(values) == REPS + 1)
    for k in ("lex", "unit", "small"):
        require(np.all(values[:, names.index(k)] <= lead + 1e-12))
    full = {k: values[:, i] for i, k in enumerate(names)}
    rare = {k: tail[:, i] for i, k in enumerate(names)}
    return full, rare, lead, bound, clock, meta


def margin_stats(meta, limited, ratios, arm, ref, hard, final_hard, floor, hardfloor, positive):
    """All arrays include the point result at index zero."""
    x = arm - ref
    xx = hard - final_hard
    qualified = np.min(x, axis=1) >= -limited - 1e-13
    protected = np.min(xx, axis=1) >= -limited - 1e-13
    out = []
    for guard in (False, True):
        low = np.maximum(floor, hardfloor) if guard else floor
        reduce = low / ratios
        twice = reduce >= 2 - 1e-12
        q = qualified & protected if guard else qualified
        good = q & twice & positive
        v, lo, hi = limits(reduce)
        out.append(
            dict(
                **meta,
                tolerance_pp=limited * 100,
                protect=int(guard),
                fixed_fraction=low[0],
                primary_fraction=ratios[0],
                ratio=v,
                ratio_lo=lo,
                ratio_hi=hi,
                qualifies=int(q[0]),
                positive=int(positive[0]),
                passes=int(good[0]),
                draws=REPS,
                quality_draws=q[1:].sum(),
                twice_draws=twice[1:].sum(),
                gain_draws=positive[1:].sum(),
                joint_draws=good[1:].sum(),
            )
        )
    return out


def paired(meta, part, rival, x, y):
    effect = 100 * (x - y)
    radius = np.quantile(abs(effect[1:] - effect[0]).max(axis=1), 0.95)
    for i, t in enumerate(MEASURES):
        val, lo, hi = limits(effect[:, i])
        yield dict(
            **meta,
            part=part,
            other=rival,
            metric=t,
            first=100 * x[0, i],
            second=100 * y[0, i],
            delta=val,
            lo=lo,
            hi=hi,
            family_lo=val - radius,
            family_hi=val + radius,
            draws=REPS,
        )


def report(group, d, a, labels):
    n = len(labels)
    rows, raw, work, active, outside = present(group, d, a, labels)
    full, rare, best, bound, clock, representative = resample(
        group, d, a, labels, raw, work, active, outside
    )
    require([p for p in POLICY if p in ARMS] == list(ARMS))
    size = active.sum()
    units = len(set(a[group + "_cluster"]))
    knots = d[group + "_knots"]
    direct = []
    for j, m in enumerate(MEASURES):
        q = representative[j]
        direct.append(
            dict(
                group=group,
                n=n,
                metric=m,
                active=size,
                distinct=units,
                switches=len(d[group + "_events"]),
                knots=len(knots),
                fixed_rules=len(knots) + 1,
                first_region=q,
                above=knots[q - 1] if q else "",
                up_to=knots[q] if q < len(knots) else "",
                lexical=100 * full["lex"][0, j],
                sum=100 * full["unit"][0, j],
                small=100 * full["small"][0, j],
                optimum=100 * best[0, j],
            )
        )
    pairs, values, prices, intervals, thresholds = [], [], [], [], []
    for end in ENDS:
        ref = full[end]
        hard = rare[end]
        for j, k in enumerate(ARMS):
            x = full[end + "." + k]
            z = rare[end + "." + k]
            paid = clock[:, 2 * j]
            cheap = clock[:, 2 * j + 1]
            require((paid > 0).all())
            info = dict(group=group, n=n, rule=k, final=end)
            values.append(
                dict(
                    **info,
                    units=units,
                    nontrivial=size,
                    offlist=int(outside.sum()),
                    full_fraction=paid[0],
                    cheap_fraction=cheap[0],
                    calls=int(round(paid[0] * size)),
                    all_ratio=1 / paid[0],
                    all_ratio_lo=limits(1 / paid)[1],
                    all_ratio_hi=limits(1 / paid)[2],
                )
            )
            for peer in (end, "historical." + k, end + "." + ARMS[1 - j]):
                pairs.extend(paired(info, "all", peer, x, full[peer]))
                pairs.extend(paired(info, "offlist", peer, z, rare[peer]))
            for cost in PRICES:
                bill = paid + cost * cheap
                rival = hull(full["lex"], best, ref, bill, cost)
                diff = x - rival
                positive = np.min(diff, axis=1) > 1e-13
                ts = dict(**info, small_price=cost)
                intervals.extend(paired(ts, "all", "best_mixture", x, rival))
                prices.append(
                    dict(
                        **ts,
                        normalized_cost=bill[0],
                        exact_gain=100 * diff[0, 0],
                        f1_gain=100 * diff[0, 1],
                        draws=REPS,
                        both_positive=positive[1:].sum(),
                    )
                )
                if cost == 0:
                    for tol in (0.0, 0.01):
                        floor = required(best, ref, tol)
                        hardfloor = required(bound, hard, tol)
                        thresholds.extend(
                            margin_stats(
                                info, tol, paid, x, ref, z, hard, floor, hardfloor, positive
                            )
                        )
    return dict(
        panels=rows,
        direct=direct,
        paired=pairs,
        values=values,
        prices=prices,
        intervals=intervals,
        thresholds=thresholds,
    )
