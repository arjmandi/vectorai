"""Replay decisions and paired intervals from public sufficient counts, without reading any prompts."""

import numpy as np

from .scope_pair import PRIMARY, TIMES, check
from .scope_pair_grade import GROUPS, weights
from .scope_value import DERIVATIVE, FUNCS, ORDINARY, PRIMARY_TESTS, WEIGHTS
from .scope_value_eval import BOTH, CAP, SCORES, TASKS


def subset(x, k):
    check(k in TASKS)
    if k == "all":
        return x.sum(1)
    if k == "required":
        return x[:, :3].sum(1)
    return x[:, GROUPS.index(k)]


def counts(panel):
    scores = []
    coupled = []
    cap = []
    for i, k in enumerate(TASKS):
        row = panel["capacity"][:, i].sum(0)
        n = int(row[0])
        check(int(subset(panel["population"], k).sum()) == n)
        cap.append(dict(subset=k, **dict(zip(CAP, map(int, row), strict=True))))
        for j, t in enumerate(TIMES):
            x = subset(panel["score"][j], k).sum(0).astype("i8")
            for h, name in enumerate(FUNCS):
                s = dict(zip(SCORES, map(int, x[h]), strict=True))
                for typ in ("pair", "single"):
                    size = s[typ + "_two"]
                    ties = s[typ + "_ties"]
                    check((size - ties) % 2 == 0)
                    win = (size - ties) // 2
                    loss = s["supported"] - ties - win
                    check(win >= 0 and loss >= 0)
                    s.update(
                        {
                            typ + "_strict": win,
                            typ + "_wrong": loss,
                            typ + "_credit": size / 2,
                            typ + "_pct": 100 * size / (2 * n)
                            if k not in ("all", "stable")
                            else "",
                        }
                    )
                scores.append(
                    dict(
                        strength=t,
                        method=name,
                        probe=WEIGHTS.get(name, name),
                        subset=k,
                        n=n,
                        **s,
                        both_pct=100 * s["both"] / n,
                    )
                )
            joint = subset(panel["paired"][j], k).sum(0)
            a, b = (x[FUNCS.index(key)] for key in ("exact", "exchange"))
            coupled.append(
                dict(
                    strength=t,
                    subset=k,
                    n=n,
                    **dict(zip(BOTH, map(int, joint), strict=True)),
                    pair_credit=(a[1] + b[1]) / 4,
                    free_both=(a[7] + b[7]) / 2,
                )
            )
    return scores, coupled, cap


def ci(z, n=6):
    q = np.array([0.025, 0.975, 0.025 / n, 1 - 0.025 / n])
    check(np.isfinite(z).all())
    a, b, c, d = np.quantile(z[1:], q)
    return dict(observed=z[0], low=a, high=b, low6=c, high6=d)


def comparisons(x, t, w):
    r = subset(x["score"][t], "required").astype("d")
    n = subset(x["population"], "required").astype("d")
    den = w @ n
    check((den > 0).all())

    def credit(name):
        return r[:, FUNCS.index(name), 1] / 2

    exact = credit("exact")
    neutral = r[:, 0, 0] / 2
    paired = (exact + credit("exchange")) / 2
    settings = [
        ("exact", "neutral", exact, neutral),
        ("two_backgrounds", "neutral", paired, neutral),
        ("passage", "exact", credit("passage"), exact),
        (DERIVATIVE, ORDINARY, credit(DERIVATIVE), credit(ORDINARY)),
        *[
            (PRIMARY + "@draw" + k, DERIVATIVE, credit(PRIMARY + "@draw" + k), credit(DERIVATIVE))
            for k in ("33", "65537")
        ],
    ]
    check(len(settings) == 6)
    paired = []
    for name, base, a, b in settings:
        trials = 100 * (w @ (a - b)) / den
        paired.append(
            dict(
                strength=TIMES[t],
                method=name,
                baseline=base,
                earned=a.sum(),
                control=b.sum(),
                n=int(n.sum()),
                draws=len(w) - 1,
                **ci(trials),
            )
        )
    rates = []
    for i, method in enumerate(FUNCS):
        columns = np.column_stack([r[:, i, 1] / 2, r[:, i, 4] / 2, r[:, i, 7], r[:, i, 10]])
        values = 100 * (w @ columns) / den[:, None]
        for j, metric in enumerate(("pair", "single", "both", "changed")):
            item = ci(values[:, j], 1)
            rates.append(
                dict(
                    strength=TIMES[t],
                    method=method,
                    metric=metric,
                    earned=columns[:, j].sum(),
                    n=int(n.sum()),
                    draws=len(w) - 1,
                    **{k: item[k] for k in ("observed", "low", "high")},
                )
            )
    return paired, rates


def exchanges(x):
    out = []
    n = int(subset(x["population"], "required").sum())
    for i, t in enumerate(TIMES):
        for j, k in enumerate(PRIMARY_TESTS):
            v = x["null"][i, j, :, 0].astype("d") / 2
            ties = x["null"][i, j, :, 1]
            above = int((v[1:] >= v[0]).sum())
            p = (above + 1) / len(v)
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            out.append(
                dict(
                    strength=t,
                    method=k,
                    n=n,
                    earned=v[0],
                    ties=int(ties[0]),
                    null_draws=len(v) - 1,
                    at_least=above,
                    mean=v[1:].mean(),
                    low=lo,
                    high=hi,
                    raw_p=p,
                    adjusted_p=min(1.0, p * len(PRIMARY_TESTS)),
                )
            )
    return out


def report(x):
    summary, world, cap = counts(x)
    w = weights(len(x["population"]))
    comparisons_all = []
    rates = []
    for t in range(len(TIMES)):
        a, b = comparisons(x, t, w)
        comparisons_all.extend(a)
        rates.extend(b)
    return dict(
        summary=summary,
        world=world,
        ceiling=cap,
        permutation=exchanges(x),
        paired=comparisons_all,
        rates=rates,
    )
