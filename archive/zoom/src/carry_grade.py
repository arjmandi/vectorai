"""Separate guaranteed set retention from accuracy of the reviewer and work saved."""

import numpy as np

from .carry import DEPTH, METHODS
from .rooted_score import means
from .shelves_grade import resamples, titles
from .vertex_score import group, indices

OUT = ("items", "words", "complete", "fraction", "any")
SEED = 28031


def choose_x(x, states):
    return x[np.arange(len(x)), :, states]


def costs(schedule, states, prices):
    prefix = choose_x(schedule.known, states)
    inspected = np.bitwise_count(prefix)
    paid = choose_x(schedule.cost, states)
    check = ((prefix[:, :, :, None] >> np.arange(3)) & 1) * prices[:, None, None, :]
    if not np.array_equal(check.sum(3), paid):
        raise ArithmeticError("Different token charge")
    return dict(
        paid=paid,
        opened=inspected,
        forecast=schedule.forecast,
        bill=choose_x(schedule.expected, states),
        items=choose_x(schedule.shown, states),
    )


def charges(data, book):
    result = []
    records = []
    for (exam, margin), s in data.items():
        total = s["bill"][:, 0]
        if np.any(total <= 0):
            raise ArithmeticError("Invalid all-at-once price")
        for j, k in enumerate(METHODS):
            v = s["bill"][:, j]
            common = dict(kind=exam, margin=margin, method=k)
            report = means(
                book,
                np.full(len(book), True, dtype=bool),
                dict(cost=v, predicted=s["forecast"][:, j], full=total, rate=v / total),
            )
            row = dict(
                **common,
                **report,
                pooled=v.sum(),
                all_pooled=total.sum(),
                share=v.sum() / total.sum(),
                factor=total.sum() / v.sum() if v.sum() else "",
            )
            for h, d in enumerate(DEPTH):
                row[f"count_{d}"] = s["opened"][:, j, h].sum()
                row[f"charge_{d}"] = s["paid"][:, j, h].sum()
                row[f"none_{d}"] = (s["opened"][:, j, h] == 0).sum()
                row[f"items_{d}"] = s["items"][:, j, h].mean()
            result.append(row)
            if margin == "main":
                for g in np.unique(group(book)):
                    use = group(book) == g
                    records.append(
                        dict(
                            **common,
                            work=g,
                            n=use.sum(),
                            spent=v[use].sum(),
                            all=total[use].sum(),
                            forecast=s["forecast"][use, j].sum(),
                            zero=(s["opened"][use, j, -1] == 0).sum(),
                        )
                    )
    return result, records


def comparison(data, book):
    idx, sizes = indices(book, np.full(len(book), True, dtype=bool))
    dist = resamples(np.random.default_rng(SEED), "title", sizes, 20000)
    rows = []
    for (exam, margin), s in data.items():
        anchor = METHODS.index("adaptive")
        v = titles(s["bill"][idx], sizes)
        # Compare average *cost* under each policy giving every work equal weight.
        samples = dist @ v
        for other in ("all", "fixed", "reduction", "cheap", "uniform"):
            j = METHODS.index(other)
            main = exam == "machine" and margin == "main" and other in ("fixed", "reduction")
            saving = samples[:, j] - samples[:, anchor]
            lo, hi, lower, upper = np.quantile(saving, [0.025, 0.975, 0.0125, 0.9875])
            rows.append(
                dict(
                    kind=exam,
                    margin=margin,
                    left=other,
                    right="adaptive",
                    works=len(sizes),
                    primary=int(main),
                    saving=(v[:, j] - v[:, anchor]).mean(),
                    lower=lo,
                    upper=hi,
                    adjusted_low=lower if main else "",
                    adjusted_high=upper if main else "",
                    wins=(s["bill"][:, j] > s["bill"][:, anchor]).sum(),
                    losses=(s["bill"][:, j] < s["bill"][:, anchor]).sum(),
                )
            )
    return rows


def quality(values, book, need):
    results = []
    for key, v in values.items():
        exam, margin, method = key
        if v.shape != (len(book), len(DEPTH), len(OUT)):
            raise ValueError("Check replay shape")
        for subset, sel in (("all", need > 0), ("four", need == 4)):
            for j, d in enumerate(DEPTH):
                m = {k: v[:, j, i] for i, k in enumerate(OUT)}
                stats = means(book, sel, m)
                info = dict(kind=exam, margin=margin, method=method, subset=subset, depth=d)
                base = values[exam, margin, "teacher"][:, j, 2]
                if method == "adaptive" and (
                    np.any(m["complete"] < base)
                    or np.any(m["fraction"] < values[exam, margin, "teacher"][:, j, 3])
                ):
                    raise ArithmeticError("Dropped a reference hit")
                results.append(
                    dict(
                        **info,
                        **stats,
                        count=int(m["complete"][sel].sum()),
                        gain=((m["complete"] > base) & sel).sum(),
                        loss=((m["complete"] < base) & sel).sum(),
                        total_words=m["words"][sel].sum(),
                    )
                )
    return results
