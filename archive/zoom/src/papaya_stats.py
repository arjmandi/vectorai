"""Score within-sample matched costs and uncertainty against newly selected mixtures."""

import numpy as np

from .guten import check
from .mango_grade import FIELDS, QUALITY, denominators
from .mango_replay import REFERENCE
from .papaya import ARMS
from .papaya_grade import choose, info, positions
from .pear_budget import mixture
from .quince_fixed import SIZE, details
from .quince_stats import compare, matrix


def fixed_detail(i):
    if i < SIZE:
        return details(i)
    p, k = divmod(i - SIZE, 8)
    r, u, v, t = ARMS[p]
    return dict(
        index=i,
        ordering="conditional",
        u=u,
        v=v,
        bonus=t * 0.5,
        mode="reader",
        decoder="paid",
        reader=r,
        depth=k + 1,
    )


def cheapest(stage, limit, fixed):
    x = fixed.sum(1) / denominators(limit)
    rows = []
    for eps in (0.0, 0.01):
        floor = x[REFERENCE, :4] - eps
        q = x[:, :4]
        bill = x[:, 6]
        cert = mixture(q, bill + 1, floor)
        check(cert.feasible and abs(cert.lower - cert.upper) < 1e-7)
        eligible = np.all(q + 1e-12 >= floor, axis=1)
        fixed_best = bill[eligible].min()
        for i in np.flatnonzero(cert.weight > 0):
            rows.append(
                dict(
                    stage=stage,
                    tolerance=eps,
                    entries=len(x),
                    single=fixed_best,
                    lower=cert.lower - 1,
                    upper=cert.upper - 1,
                    share=cert.weight[i],
                    **fixed_detail(int(i)),
                    **dict(zip(QUALITY, cert.mean, strict=True)),
                    **{"dual_" + key: v for key, v in zip(QUALITY, cert.multiplier, strict=True)},
                )
            )
    return rows


def selection(x):
    return {str(k): int(i) for k, i in zip(x["roles"], x["selected"], strict=True)}


def roster(stage, limit, x, fixed, frontier):
    n, late, hard = map(int, limit.sum(0))
    denom = denominators(limit)
    f = fixed.sum(1) / denom
    ref = f[REFERENCE, :4]
    roster = selection(x)
    check(all(roster[k] == v for k, v in positions().items()))
    if stage == "tune":
        check(choose(x["totals"], limit, ref) == roster)
    mean = x["values"].sum(2) / denom
    check((mean[:, :, 6] == mean[:, :1, 6]).all() and (mean[:, :, :6] <= 1.0 + 1e-10).all())
    records = []
    price = {z["tolerance"]: z["upper"] for z in frontier}
    for (role, i), z in zip(roster.items(), mean, strict=True):
        for label, y in zip(("reader", "shuffle", "assigned"), z, strict=True):
            gap = max(0.0, max(ref - y[:4]))
            records.append(
                dict(
                    stage=stage,
                    role=role,
                    allocation=label,
                    **info(i),
                    n=n,
                    late_n=late,
                    hard_n=hard,
                    **dict(zip(FIELDS, y, strict=True)),
                    deficit=gap,
                    strict=int(gap <= 1e-12),
                    tolerance=int(gap <= 0.01 + 1e-12),
                    strict_ratio=price[0.0] / y[6],
                    tol_ratio=price[0.01] / y[6],
                )
            )
    return records


def extra(w, obs, template, name, ours, other):
    yy = w @ (ours[:, :4] - other[:, :4])
    a = w @ ours[:, :4]
    b = w @ other[:, :4]
    div = np.where(obs > 0, obs, np.nan)
    gain = 100 * yy / div
    out = []
    for k, key in enumerate(QUALITY):
        keep = np.isfinite(gain[1:, k])
        lo, hi = np.quantile(gain[1:, k][keep], [0.025, 0.975])
        out.append(
            dict(
                template,
                against=name,
                metric=key,
                n=int(obs[0, k]),
                mine=100 * a[0, k] / div[0, k],
                rival=100 * b[0, k] / div[0, k],
                delta=gain[0, k],
                lo=lo,
                hi=hi,
                defined=int(keep.sum()),
            )
        )
    return out


def intervals(stage, limit, x, fixed, prior):
    w, c, p = matrix(limit, fixed)
    out = []
    vals = dict(zip(x["roles"], x["values"], strict=True))
    for role, i in selection(x).items():
        y, z, r = vals[role]
        base = compare(stage, role, i, w, c, p, fixed[REFERENCE], y, z)
        out += base
        out += extra(w, c, base[0], "assigned", y, r)
        if role == "main_6":
            for rival in positions():
                if rival != role and not rival.startswith("main_"):
                    out += extra(w, c, base[0], rival, y, vals[rival][0])
        if role.endswith("_4"):
            other = prior["values"][prior["selected"][0]]
            out += extra(w, c, base[0], "earlier_half", y, other)
    for name, i, j in zip(
        ("earlier_half", "earlier_two"), prior["selected"][:2], (0, 1), strict=True
    ):
        out += compare(
            stage, name, i, w, c, p, fixed[REFERENCE], prior["values"][i], prior["random"][j]
        )
    return out
