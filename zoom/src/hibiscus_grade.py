"""Reselect the most demanding comparison on each paired passage resample."""

import numpy as np

from .clover import SIZES, Policy
from .clover_compare import panel, weights
from .clover_grade import METRICS, TRAJECTORY
from .edelweiss_counts import LEVELS, PAIRS, RESPONSE, TALLY, certify
from .guten import check
from .hibiscus_fit import FAMILIES, menu
from .lilac_grade import DRAWS, SEED
from .myrtle_grade import joined


def policies():
    return [
        Policy("hibiscus", r.tag, r.form, "read", r.response, 12 if r.form == "previous" else 6)
        for r in menu()
    ]


def pools(picked, names):
    size = len(menu())
    prior = list(range(size, len(names)))
    check(len(prior) == 830)
    choices = {k: [i for i, t in enumerate(menu()) if t.accepts(k)] for k in FAMILIES}
    keep = {x["group"]: int(x["index"]) for x in picked}
    check(all(keep[k] in choices[k] for k in FAMILIES))
    direct = choices["direct"]
    union = direct + prior
    check(len(union) == 938)
    yield "primary", keep["primary"], "primary", union, False
    yield "primary", keep["primary"], "fixed", union, True
    yield "primary", keep["primary"], "previous", prior, False
    yield "primary", keep["primary"], "ordinary", choices["ordinary"], False
    yield "primary", keep["primary"], "shuffle", choices["shuffle"], False
    yield "primary", keep["primary"], "direct", direct, False
    yield "primary", keep["primary"], "selected", [keep["direct"]], False
    yield (
        "primary",
        keep["primary"],
        "other",
        [i for i in range(len(names)) if i != keep["primary"]],
        False,
    )
    for family in FAMILIES[1:]:
        j = keep[family]
        yield family, j, "previous", prior, False
        yield family, j, "all_direct", [i for i in union if i != j], False


def evaluate(names, x, count, w, tests, metric, through, chunk):
    width = 1 if through else 4
    check(x.shape == (len(count), width, len(names)))
    seen = np.zeros((len(tests), len(w), width, 2))
    leads = []
    for start in range(0, len(w), chunk):
        take = slice(start, start + chunk)
        v = panel(x, count, w[take])
        for h, (_, i, _, pool, fixed) in enumerate(tests):
            r = np.take(v, pool, axis=2)
            if fixed and not through:
                lead = r[:, 1:].mean(1).argmax(1)
                best = r[np.arange(len(v)), :, lead]
                if not start:
                    leads.append(np.full(width, pool[lead[0]]))
            else:
                best = r.max(2)
                if not start:
                    leads.append(np.take(pool, r[0].argmax(1)))
            seen[h, take, :, 0] = v[:, :, i]
            seen[h, take, :, 1] = best
    check(len(leads) == len(tests))
    out = []
    for h, (family, j, label, ids, fixed) in enumerate(tests):
        values = seen[h]
        entries = ["through"] if through else [*SIZES, "mean", "worst"]
        for i, k in enumerate(entries):
            if k == "mean":
                a = values[:, 1:].mean(1)
                leader = names[leads[h][0]] if fixed else "per_width"
            else:
                if k == "worst":
                    gap = values[:, 1:, 0] - values[:, 1:, 1]
                    t = gap.argmin(1) + 1
                    a = values[np.arange(len(w)), t]
                    leader = names[leads[h][t[0]]]
                else:
                    a = values[:, i]
                    leader = names[leads[h][i]]
            d = a[:, 0] - a[:, 1]
            lo, hi, blo, bhi = np.quantile(d[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4])
            out.append(
                dict(
                    target=family,
                    name=names[j],
                    against=label,
                    metric=metric,
                    width=k,
                    leader=leader,
                    controls=len(ids),
                    passages=len(count),
                    n=int(count.sum()),
                    mine=a[0, 0],
                    reference=a[0, 1],
                    delta=d[0],
                    low=lo,
                    high=hi,
                    adjusted_low=blo,
                    adjusted_high=bhi,
                    draws=len(w) - 1,
                    seed=SEED,
                )
            )
    return out


def compare(reports, picked, draws=DRAWS, chunk=320):
    names, base = joined(reports)
    w = weights(len(base), draws)
    tests = list(pools(picked, names))
    rows = []
    for j, key in enumerate(METRICS):
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        rows += evaluate(names, x, base[:, j], w, tests, key, False, chunk)
    for j, key in enumerate(TRAJECTORY):
        x = np.concatenate([d["all_three"][:, :, j] for _, d in reports], axis=1)
        rows += evaluate(names, x[:, None, :], base[:, (0, 2, 3)[j]], w, tests, key, True, chunk)
    return rows


def direction(names, b, x, draws=DRAWS):
    certify(b, x)
    w = weights(len(b), draws)
    out = []
    for key, levels, values, fields, m in (
        ("all", LEVELS, b[:, :, 0], TALLY, "can"),
        ("scope", SIZES, x[:, :, PAIRS.index("scope"), 1], RESPONSE, "positive"),
        ("affirmative", SIZES, x[:, :, PAIRS.index("affirmative"), 1], RESPONSE, "positive"),
    ):
        count = values[:, 0, 0, 0]
        check((values[..., 0] == count[:, None, None]).all())
        for s in ("correct", m):
            u = panel(values[..., fields.index(s)].transpose(0, 2, 1), count, w)
            for i, k in enumerate(levels):
                for f in (
                    "primary",
                    "conditional",
                    "combined",
                    "direct",
                    "shuffle",
                    "ordinary",
                    "simultaneous",
                ):
                    j = names.index(f)
                    for control in ("direct", "blend_direct", "blend_joint", "group_joint"):
                        c = names.index(control)
                        d = u[:, i, j] - u[:, i, c]
                        lo, hi = np.quantile(d[1:], [0.025, 0.975])
                        out.append(
                            dict(
                                reader=f,
                                against=control,
                                group=key,
                                width=k,
                                metric=s,
                                n=int(count.sum()),
                                mine=u[0, i, j],
                                reference=u[0, i, c],
                                delta=d[0],
                                low=lo,
                                high=hi,
                                draws=draws,
                                seed=SEED,
                            )
                        )
    return out
