"""Whole-article replays, opportunity costs and paired changes of terminal action."""

import numpy as np

from .guava_stats import paired
from .guten import check
from .lychee_grade import CATALOG
from .lychee_stats import extra, reallocate
from .mango_grade import FIELDS, QUALITY, denominators
from .mango_replay import REFERENCE
from .mint_grade import ORIGINAL, SIZE, controls, fixed_index, selection
from .mint_rules import NAMESP, PATHS, N, info
from .papaya import ARMS
from .papaya_stats import fixed_detail
from .pear_budget import mixture


def describe(i):
    if i < ORIGINAL:
        u = fixed_detail(i)
        return dict(
            index=i,
            ordering=u["ordering"],
            reader=u["reader"],
            depth=u["depth"],
            acquisition="prior",
            entry=-1,
        )
    a, d, j = fixed_index(i)
    h = CATALOG[PATHS[a]][1]
    return dict(
        index=i, ordering="conditional", reader=ARMS[h][0], depth=d, acquisition=NAMESP[a], entry=j
    )


def frontier(stage, limit, fixed, earlier):
    x = fixed.sum(1) / denominators(limit)
    check(x.shape == (SIZE, len(FIELDS)))
    rows = []
    for eps in (0.0, 0.01):
        floor = x[REFERENCE, :4] - eps
        q = x[:, :4]
        bill = x[:, 6]
        cert = mixture(q, bill + 1, floor)
        check(
            cert.feasible
            and abs(cert.lower - cert.upper) < 1e-7
            and cert.upper - 1 <= earlier[eps] + 1e-8
        )
        qualifying = np.all(q + 1e-12 >= floor, axis=1)
        single = bill[qualifying].min()
        for i in np.flatnonzero(cert.weight > 0):
            rows.append(
                dict(
                    stage=stage,
                    tolerance=eps,
                    entries=SIZE,
                    single=single,
                    prior=earlier[eps],
                    lower=cert.lower - 1,
                    upper=cert.upper - 1,
                    share=cert.weight[i],
                    **describe(int(i)),
                    **dict(zip(QUALITY, cert.mean, strict=True)),
                    **{"dual_" + k: v for k, v in zip(QUALITY, cert.multiplier, strict=True)},
                )
            )
    return rows


def scores(stage, x, anchor, prices):
    limit = x["limit"]
    n, late, hard = map(int, limit.sum(0))
    denom = denominators(limit)
    ref = anchor.sum(0)[:4] / denom[:4]
    choices = selection(x)
    check(all(choices[k] == v for k, v in controls().items()))
    mean = x["values"].sum(2) / denom
    check((mean[:, :, 6] == mean[:, :1, 6]).all() and (mean[:, :, :6] <= 1 + 1e-10).all())
    records = []
    for (role, (i, b)), vals in zip(choices.items(), mean, strict=True):
        a, j = divmod(i, N)
        for label, y in zip(("reader", "shuffle", "assigned"), vals, strict=True):
            gap = max(0.0, max(ref - y[:4]))
            check(y[6] * n == n * b // 64)
            records.append(
                dict(
                    stage=stage,
                    role=role,
                    allocation=label,
                    units=b,
                    index=i,
                    **info(a, j),
                    n=n,
                    late_n=late,
                    hard_n=hard,
                    **dict(zip(FIELDS, y, strict=True)),
                    deficit=gap,
                    strict=int(gap <= 1e-12),
                    tolerance=int(gap <= 0.01 + 1e-12),
                    strict_ratio=prices[0.0] / y[6],
                    tol_ratio=prices[0.01] / y[6],
                )
            )
    return records


def switches(study, i, level):
    a, j = divmod(i, N)
    n = len(level)
    row = np.flatnonzero(level)
    old = study.incumbent[a, row, level[row] - 1]
    new = study.choices[a, level[row] - 1, j, row]
    x = study.menu[a, row, old]
    y = study.menu[a, row, new]
    check(np.all(x[new == old] == y[new == old]))
    return dict(
        changed=int((old != new).sum()),
        fallback=int((new == 8).sum()),
        gain=int((y[:, 0] > x[:, 0]).sum()),
        loss=int((y[:, 0] < x[:, 0]).sum()),
        better=int((y[:, 1] > x[:, 1]).sum()),
        worse=int((y[:, 1] < x[:, 1]).sum()),
        net=100 * (y[:, 0] - x[:, 0]).sum() / n,
    )


def compare(stage, study, x, w, counts, panel, anchor):
    out = []
    movement = []
    prior = {}
    new = {}
    main = {}
    for (role, (i, b)), vals in zip(selection(x).items(), x["values"], strict=True):
        a, j = divmod(i, N)
        route = PATHS[a]
        if (route, b) not in prior:
            saved = study.base.paths(route, b)
            earlier = reallocate(study.base, route, b, w, counts, saved)
            prior[route, b] = earlier
        if (i, b) not in new:
            new[i, b] = reallocate(study, i, b, w, counts, vals)
        pair, expected, d, change = new[i, b]
        before = prior[route, b]
        z, bill = pair[0]
        old = before[0][0][0]
        check(np.array_equal(before[0][0][1], bill) and np.array_equal(before[2], d))
        check(np.array_equal(z[:, 6:], old[:, 6:]))
        body = paired(stage, role, i, w, counts, panel, anchor, *pair)
        body += extra(body[0], "uniform", z, expected, counts)
        body += extra(body[0], "incumbent", z, old, counts)
        if role == "primary" or role.startswith("primary_"):
            main[b] = z
        else:
            body += extra(body[0], "primary", z, main[b], counts)
        out += body
        levels = study.amounts(a, b)[0]
        delta = switches(study, i, levels)
        check(abs(delta["net"] - 100 * (z[0, 0] - old[0, 0]) / counts[0, 0]) < 1e-8)
        check(np.array_equal(np.bincount(levels, minlength=9), d))
        movement.append(
            dict(
                stage=stage,
                role=role,
                index=i,
                units=b,
                mean_changed_pct=change,
                **{"depth_" + str(k): int(t) for k, t in enumerate(d)},
                calls=int(bill[0]),
                opening=int(sum(d[1:])),
                repeat=int(bill[0] - sum(d[1:])),
                **delta,
            )
        )
    return out, movement
