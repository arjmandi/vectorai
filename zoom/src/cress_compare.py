"""Reselect the whole-policy frontiers and the qualifying prices inside each book draw."""

import numpy as np

from .azalea_compare import DRAWS, SEED, weights
from .cress_finish import BILL, menu
from .cress_front import CATEGORIES, ENDPOINTS, EPS, MARKETS, aggregate, families, frontier
from .cress_grade import BUDGET, CHANGE, OUTPUT, STUDIES
from .guten import check
from .poppy_decision import book, designs
from .thyme import FORMER
from .tulip import ROOT

BRIDGES = (
    "selected_direct",
    "independent",
    "shuffled",
    "free",
    "prior4",
    "former",
    "all_joint",
    "all_matched",
)
RAW = ("same_paid_raw", "same_paid_nested")
EXTERNAL = ("poppy_direct", "poppy_all", "length_all")
QUANTILES = (0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4, 0.025 / 8, 1 - 0.025 / 8)
BLOCK = 96


def summary(g):
    n, y, p = g.group("all")
    joint = p.sum(0)
    fee = np.stack([g.costs(joint, k) for k in BILL], axis=-1)
    data = np.concatenate([y.sum(0), g.extra.sum(0)], axis=-1)
    transitions = g.transitions.sum(0)
    out = []
    for j, key in enumerate(g.names):
        for h, w in enumerate((48, 112, 224)):
            row = dict(
                name=key,
                width=w,
                n=int(n.sum()),
                **dict(zip(BILL, fee[j], strict=True)),
                f1_pct=data[j, h, 0] * 100 / n.sum(),
                hit_pct=data[j, h, 1] * 100 / n.sum(),
            )
            row.update(dict(zip(OUTPUT, data[j, h], strict=True)))
            row.update(dict(zip(CHANGE, transitions[j], strict=True)))
            out.append(row)
    return out


def fixed_links(g, anchors):
    rows = []
    for h in range(3):
        choice = menu().choices[anchors[h]]
        k = choice.plan.goal
        index = g.names.index
        rows.append(
            [
                anchors[h + 3],
                index(choice.name.replace("_power_", "_independent_")),
                index(choice.name.replace("_stop_", "_shuffle_")),
                index(choice.name.replace("_nested", "_free")),
                index(k + "_prior_cap_4_predicted_nested"),
                index(FORMER),
                anchors[6],
                index(k + "_prior_all_0_predicted_nested"),
            ]
        )
    return np.array(rows, dtype="i")


def external(g):
    with np.load(ROOT / "results" / "poppy_test_books.npz") as p:
        check(np.array_equal(p["books"], g.books) and tuple(p["policies"]) == g.old)
        mask = designs(book(g.old))["direct"]
        v = p["values"][..., :2]
        names = p["names"].tolist()
    with np.load(ROOT / "results" / "thyme_books.npz") as p:
        check(np.array_equal(p["books"], g.books))
        u = p["values"][:, -128:, :, :2]
        tail = p["names"].tolist()[-128:]
    check(len(tail) == 128 and mask.sum() == 472)
    content = np.concatenate((v, u), axis=1)
    partitions = [
        np.flatnonzero(mask),
        np.arange(len(names)),
        np.arange(len(names), len(names) + len(tail)),
    ]
    return names + tail, content, partitions


def reference(matched, key):
    if key == "all":
        return matched[:, 0]
    if key == "many":
        return matched[:, 1]
    if key == "few":
        return matched[:, 0] - matched[:, 1]
    if key == "diffuse":
        return matched[:, 2]
    check(key == "concentrated")
    return matched[:, 0] - matched[:, 2]


def labels_for(g, left, right, mix, index, raw_best, raw_names, extra):
    labels = {}

    def add(i, key, j, k, ratio):
        def name(q):
            return g.names[q] if q >= 0 else ""

        labels[i, key] = [(name(a), name(b), t) for a, b, t in zip(j, k, ratio, strict=True)]

    for i in range(3):
        for t, key in enumerate(CATEGORIES):
            a = left[i, t]
            if key == "mixture":
                add(i, key, a, right[i], mix[i])
            else:
                add(i, key, a, [-1] * 8, [0.0] * 8)
        for t, key in enumerate(BRIDGES):
            add(i, key, [index[i, t]] * 8, [-1] * 8, [0.0] * 8)
        for t, key in enumerate(RAW):
            labels[i, key] = [(raw_names[j], "", 0.0) for j in raw_best[t][i]]
        for k, r in extra.items():
            labels[i, k] = r
    return labels


def paired(g, key, n, anchors, values, labels):
    out = []
    own = values["mine"]
    for tag, v in values.items():
        if tag == "mine":
            continue
        use = np.concatenate((v, v[..., :6].reshape(*v.shape[:2], 3, 2).mean(-2)), axis=-1)
        subject = np.concatenate((own, own[..., -2:]), axis=-1)
        check(use.shape == subject.shape)
        diff = subject - use
        for i, goal in enumerate(STUDIES):
            valid = np.isfinite(diff[1:, i, 0])
            check(np.all(np.isfinite(diff[1:, i]) == valid[:, None]))
            delta = diff[1:, i][valid]
            limits = (
                np.quantile(delta, QUANTILES, axis=0) if len(delta) else np.full((6, 10), np.nan)
            )
            for h, (metric, width) in enumerate(
                (*ENDPOINTS, ("f1", "per_width"), ("hit", "per_width"))
            ):
                winner, other, t = labels[i, tag][h] if h < 8 else ("by_width", "", 0.0)
                q = limits[:, h]
                out.append(
                    dict(
                        group=key,
                        goal=goal,
                        name=g.names[anchors[i]],
                        against=tag,
                        metric=metric,
                        width=width,
                        n=int(n),
                        leader=winner,
                        second=other,
                        weight=t,
                        mine=subject[0, i, h],
                        rival=use[0, i, h],
                        delta=diff[0, i, h],
                        lo=q[0],
                        hi=q[1],
                        sim_lo=q[2],
                        sim_hi=q[3],
                        joint_lo=q[4],
                        joint_hi=q[5],
                        positive=np.count_nonzero(delta[:, h] > 1.0e-10),
                        available=len(delta),
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return out


def band(v):
    if not len(v):
        return (np.nan, np.nan)
    return tuple(np.quantile(v, [0.025, 0.975]))


def floor_rows(key, g, anchors, ref, price, lowest, winner, count):
    rows = []
    for i, goal in enumerate(STUDIES):
        for tag, j in (("subject", i), ("full", 3)):
            deficit = np.max(ref[:, j, :6] - ref[:, i, :6], axis=1)
            for eps in (0, 1):
                okay = deficit <= eps + EPS
                for t, market in enumerate(MARKETS):
                    costs = lowest[:, j, eps, t]
                    valid = np.isfinite(costs)
                    ratio = costs / price[:, i]
                    both = valid & okay
                    lo, hi = band(ratio[1:][valid[1:]])
                    left, right = band(ratio[1:][both[1:]])
                    idx = winner[j, eps, t]
                    rows.append(
                        dict(
                            group=key,
                            goal=goal,
                            name=g.names[anchors[i]],
                            threshold=tag,
                            floor=g.names[anchors[6 if j == 3 else i]],
                            tolerance=eps,
                            market=market,
                            n=int(count[0]),
                            mine=price[0, i],
                            rival=costs[0],
                            cheapest=g.names[idx] if idx >= 0 else "",
                            gap=deficit[0],
                            meets=int(okay[0]),
                            ratio=ratio[0],
                            lo=lo,
                            hi=hi,
                            qualified_lo=left,
                            qualified_hi=right,
                            enough=int(both[0] and ratio[0] >= 2),
                            eligible=valid[1:].sum(),
                            qualifies=okay[1:].sum(),
                            both=both[1:].sum(),
                            doubled=np.count_nonzero((ratio[1:] >= 2) & both[1:]),
                            draws=DRAWS,
                            seed=SEED,
                        )
                    )
    return rows


def cost_rows(key, g, anchors, link, w, count, prices):
    # Also include comparisons on mechanisms with different information budgets.
    amounts = []
    for k in BILL:
        ids = np.column_stack([anchors[:3], link])
        amounts.append(w @ g.costs(prices, k)[:, ids].reshape(len(g.books), -1))
    v = np.stack(amounts, axis=-1).reshape(len(w), 3, 1 + len(BRIDGES), len(BILL))
    rows = []
    for h, goal in enumerate(STUDIES):
        for j, tag in enumerate(BRIDGES):
            for d, kind in enumerate(BILL):
                a = v[:, h, 0, d]
                b = v[:, h, j + 1, d]
                gain = (b - a) / count
                lo, hi = band(gain[1:])
                ratios = np.divide(b, a, out=np.full_like(b, np.nan), where=a > 0.0)
                low, high = band(ratios[1:][a[1:] > 0])
                rows.append(
                    dict(
                        group=key,
                        goal=goal,
                        against=tag,
                        charge=kind,
                        n=int(count[0]),
                        name=g.names[anchors[h]],
                        competitor=g.names[link[h, j]],
                        mine=a[0],
                        rival=b[0],
                        saved=gain[0],
                        lo=lo,
                        hi=hi,
                        ratio=ratios[0],
                        ratio_lo=low,
                        ratio_hi=high,
                        available=np.count_nonzero(a[1:] > 0),
                        doubled=np.count_nonzero(ratios[1:] >= 2),
                        draws=DRAWS,
                        seed=SEED,
                    )
                )
    return rows


def study(g, key, anchors, matched, raw_names):
    n, y, p = g.group(key)
    w = weights(len(n))
    count = w @ n
    check((count > 0).all())
    old = external(g) if key == "all" else None
    own = reference(matched, key)
    types = families(g)
    index = fixed_links(g, anchors)
    main = np.asarray([*anchors[:3], anchors[6]], dtype="i")
    tags = (*CATEGORIES, *BRIDGES, *RAW, *(EXTERNAL if old else ()), "mine")
    stats = {k: np.empty((len(w), 3, 8)) for k in tags}
    costs = g.costs(p)
    floor = np.empty((len(w), 4, 2, 3))
    values = np.empty((len(w), 4, 8))
    labels = winner = None
    for start in range(0, len(w), BLOCK):
        sl = slice(start, start + BLOCK)
        batch = w[sl]
        x = aggregate(batch, n, y)
        f = batch @ costs
        calls = f.astype("i8")
        check(np.array_equal(calls, f))
        v, left, right, t, rank = frontier(x, calls, types, main, (BUDGET * count[sl]).astype("i8"))
        extra = {}
        for h, k in enumerate(CATEGORIES):
            stats[k][sl] = v[:, :, h]
        for j, k in enumerate(BRIDGES):
            stats[k][sl] = x[:, index[:, j]]
        stats["mine"][sl] = x[:, main[:3]]
        if old:
            names, data, masks = old
            s = aggregate(batch, n, data)
            for k, sub in zip(EXTERNAL, masks, strict=True):
                z = s[:, sub]
                stats[k][sl] = z.max(1)[:, None, :]
                if not start:
                    extra[k] = [(names[q], "", 0.0) for q in sub[z[0].argmax(0)]]
        raw = aggregate(batch, n, own)
        raw_best = []
        for tag, step in zip(RAW, (1, 2), strict=True):
            z = raw[:, :, ::step, :]
            stats[tag][sl] = z.max(2)
            if not start:
                raw_best.append(z[0].argmax(1) * step)
        rng = np.arange(len(batch))[:, None, None, None]
        floor[sl] = np.where(rank < 0, np.nan, calls[rng, rank])
        values[sl] = x[:, main]
        if not start:
            winner = rank[0].copy()
            labels = labels_for(g, left[0], right[0], t[0], index, raw_best, raw_names, extra)
    quality = paired(g, key, count[0], anchors, stats, labels)
    floors = floor_rows(key, g, anchors, values, w @ costs[:, main], floor, winner, count)
    work = cost_rows(key, g, anchors, index, w, count, p)
    return quality, floors, work
