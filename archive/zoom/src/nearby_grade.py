"""Score calibration and reproduce article-level comparisons without access to the models."""

import numpy as np

from .beacon import locate, require
from .nearby import VIEWS
from .nearby_model import TARGETS

SUMMARY = ("mse", "bias", "logloss", "top", "repair_share", "shortfall_share")
PAIRS = (
    ("large", "small"),
    ("bag", "large"),
    ("window", "bag"),
    ("field", "bag"),
    ("field", "window"),
    ("field", "small"),
)


def record(view, d, articles, answers):
    n = len(articles)
    f = locate(d.y)
    match = d.source[np.arange(n), f]
    require(
        d.source.shape == (n, 8)
        and np.array_equal(d.paid_rows, np.arange(n))
        and set(answers) == set(TARGETS),
        "Grade inputs",
    )
    same = np.unique(articles, return_inverse=True)[1]
    result = []
    for target in TARGETS:
        t = answers[target]
        selection = target in ("repair", "shortfall")
        y = d.gain if target == "repair" else d.shortfall if selection else d.source
        y = y.astype(float)
        require(
            t.shape == y.shape and np.isfinite(t).all() and (t > 0).all() and (t < 1).all(),
            "Wrong predictions",
        )
        if selection:
            subset = np.flatnonzero(match)
            first = subset[np.argsort(t[subset], kind="stable")[: len(subset) // 4]]
            low = np.isin(np.arange(n), first)
        else:
            low = np.zeros(n, bool)
        eligible = match if selection else np.ones(n, bool)
        for group in range(same.max() + 1):
            rows = (same == group) & eligible
            left = low & rows
            u, v = y[rows], t[rows]
            logscore = -(u * np.log(v) + (1 - u) * np.log1p(-v))
            top = int(u[np.arange(len(u)), v.argmax(1)].sum()) if not selection else 0
            result.append(
                dict(
                    view=view,
                    target=target,
                    group=int(group),
                    n=u.size,
                    questions=len(u),
                    truth=u.sum(),
                    prediction=v.sum(),
                    square=((v - u) ** 2).sum(),
                    logloss=logscore.sum(),
                    top=top,
                    quarter=int(left.sum()),
                    shortfall=d.shortfall[rows].sum(),
                    repair=d.gain[rows].sum(),
                    shortfall_low=d.shortfall[left].sum(),
                    repair_low=d.gain[left].sum(),
                )
            )
    return result


def estimate(rows, w):
    def total(k):
        return w @ np.asarray([float(r[k]) for r in rows])

    n = total("n")
    return dict(
        mse=total("square") / n,
        bias=(total("prediction") - total("truth")) / n,
        logloss=total("logloss") / n,
        top=total("top") / total("questions"),
        repair_share=total("repair_low") / total("repair"),
        shortfall_share=total("shortfall_low") / total("shortfall"),
    )


def analyze(rows, draws=10000, seed=835290):
    groups = 1 + max(int(r["group"]) for r in rows)
    require(
        groups == 48 and len(rows) == len(VIEWS) * len(TARGETS) * groups,
        "Unexpected article totals",
    )
    weights = np.random.default_rng(seed).multinomial(
        groups, np.full(groups, 1 / groups), size=draws
    )
    w = np.vstack((np.ones(groups), weights))
    values = {}
    table = []
    changes = []
    for target in TARGETS:
        applicable = SUMMARY[:3] + (SUMMARY[4:] if target in ("repair", "shortfall") else ("top",))
        for view in VIEWS:
            selected = [r for r in rows if r["target"] == target and r["view"] == view]
            require([int(r["group"]) for r in selected] == list(range(groups)), "Missing article")
            n = sum(int(r["n"]) for r in selected)
            q = sum(int(r["quarter"]) for r in selected)
            require(n > 0 and q == (0 if "top" in applicable else n // 4), "Invalid count")
            a = estimate(selected, w)
            values[view] = a
            row = dict(
                target=target,
                view=view,
                n=n,
                quarter=q,
                truth=sum(float(r["truth"]) for r in selected) / n,
                prediction=sum(float(r["prediction"]) for r in selected) / n,
                **{k: float(v[0]) if k in applicable else "" for k, v in a.items()},
            )
            table.append(row)
        for test, control in PAIRS:
            for k in applicable:
                diff = values[test][k] - values[control][k]
                require(np.isfinite(diff).all(), "Missing denominator")
                lo, high = np.quantile(diff[1:], [0.025, 0.975])
                changes.append(
                    dict(
                        target=target,
                        view=test,
                        control=control,
                        metric=k,
                        change=diff[0],
                        lo=lo,
                        high=high,
                        draws=draws,
                    )
                )
    return table, changes
