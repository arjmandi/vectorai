"""Estimate sample and resampled differences on the same book requests."""

from bisect import bisect_left
from fractions import Fraction as F
from time import perf_counter

import numpy as np

from .cube_decision import PRIMARY, effective, threshold
from .cube_exact import one
from .cube_models import PROBES
from .cube_table import DRAWS, intervals, resamples
from .frontier import upper


def pooled(table):
    """Least cost matching the full view minus one point, without separate work caps."""
    goal = threshold(table)
    start = perf_counter()
    boundary = one(table.price, table.grades)
    best = boundary.choose(minimum=goal)
    solved = perf_counter()
    # Independent split and join. Use a different question order and find
    # the cheapest complement of each left state without rounding grades.
    a = one(table.price[::2], table.grades[::2])
    b = one(table.price[1::2], table.grades[1::2])
    possible = []
    for fee, reward in zip(a.fees, a.values, strict=True):
        target = (goal - F(reward, a.scale)) * b.scale
        k = bisect_left(b.values, -(-target.numerator // target.denominator))
        if k < len(b.fees):
            possible.append((fee + b.fees[k], -F(reward, a.scale) - F(b.values[k], b.scale)))
    if not possible or min(possible) != (best.paid, -best.utility):
        raise ArithmeticError("Inconsistent minimum and certificate")
    realized = effective(table, best.index)
    v = sum(table.grades[np.arange(table.n), best.index])
    full = int(table.price[:, 15].sum())
    if realized["tokens"].sum() != best.paid or best.utility != v or v < goal:
        raise ArithmeticError("Incorrect pooled decision")
    i = boundary.fees.index(best.paid)
    prior = F(boundary.values[i - 1], boundary.scale) if i else None
    if prior is not None and prior >= goal:
        raise ArithmeticError("A cheaper valid solution exists")
    return best, dict(
        n=table.n,
        full=full,
        full_mean=table.f1[:, 15].mean(),
        target=float(goal / table.n),
        floor=best.floor,
        states=len(boundary.fees),
        paid=best.paid,
        fraction=best.paid / full,
        achieved=float(v / table.n),
        below=float(prior / table.n) if prior is not None else None,
        shortfall=str(goal - prior) if prior is not None else None,
        excess=str(v - goal),
        solve_s=solved - start,
        check_s=perf_counter() - solved,
    )


def summarize(table, panels, draws=DRAWS):
    """A fixed panel is any one method with a given display size, or a single mask."""
    fixed = [k for k in panels if k[1] == 0]
    study = [k for k in panels if k[1] != 0]
    if len(fixed) != 53 or not study:
        raise ValueError("Incomplete fixed comparison menu")
    full = ("mask15", 0)
    k = ("field", PRIMARY)
    direct = ("direct", PRIMARY)
    second = ("answer", PRIMARY)
    if not {full, k, direct, second} <= set(panels):
        raise ValueError("Missing primary comparison")
    ids, counts = resamples(table.book, count=draws)
    n = counts @ np.bincount(ids)

    def totals(field, keys):
        return counts @ np.column_stack(
            [np.bincount(ids, weights=panels[key][field]) for key in keys]
        )

    def scores(keys):
        return totals("f1", keys) / n[:, None]

    fs, ys = scores(fixed), scores(study)
    study_f = {key: ys[:, j] for j, key in enumerate(study)}
    full_f = fs[:, fixed.index(full)]
    contrast, frontier, rankings = [], [], []
    observed = {}
    for price in ("tokens", "seconds"):
        c, q = totals(price, fixed), totals(price, study)
        mix = upper(c, fs, q)
        for j, key in enumerate(study):
            a, b = int(mix.left[0, j]), int(mix.right[0, j])
            w = mix.weight[0, j]
            target = q[0, j]
            cost = c[0, a] + w * (c[0, b] - c[0, a])
            if cost > target + 1e-8 or not np.isclose(
                mix.value[0, j], fs[0, a] + w * (fs[0, b] - fs[0, a])
            ):
                raise ArithmeticError("Invalid matched lottery")
            diff = ys[:, j] - mix.value[:, j]
            if key == k:
                observed[price] = diff
            frontier.append(
                dict(
                    label=key[0],
                    pct=key[1],
                    price=price,
                    budget=target / table.n,
                    actual=cost / table.n,
                    left=fixed[a][0],
                    right=fixed[b][0],
                    share=w,
                    method=ys[0, j],
                    best=mix.value[0, j],
                    **intervals(diff),
                )
            )
    contrasts = {
        "field_minus_direct": study_f[k] - study_f[direct],
        "field_minus_fixed": observed["tokens"],
        "field_minus_full": study_f[k] - full_f,
        "answer_minus_field": study_f[second] - study_f[k],
    }
    for name, effect in contrasts.items():
        contrast.append(dict(name=name, family=4, **intervals(effect, 4)))
    diagnostics = {"field_minus_time_mixture": observed["seconds"]}
    for p in PROBES:
        baseline = study_f[p, PRIMARY]
        for role, ref in [("direct", study_f[direct]), ("field", study_f[k]), ("full", full_f)]:
            diagnostics[f"{p}_minus_{role}"] = baseline - ref
    for label in ("before", "abstain", "amend_oracle"):
        diagnostics[f"answer_minus_{label}"] = study_f[second] - study_f[label, PRIMARY]
    for name, effect in diagnostics.items():
        contrast.append(dict(name=name, family=1, **intervals(effect)))
    for keys, values in ((fixed, fs), (study, ys)):
        for j, key in enumerate(keys):
            y = panels[key]
            if any(len(v) != table.n for v in y.values()):
                raise ValueError("Missing answers")
            if not np.isclose(y["f1"].mean(), values[0, j]):
                raise ArithmeticError("Inconsistent pooled estimate")
            summary = {
                name: v.mean() for name, v in y.items() if name not in ("first", "final", "f1")
            }
            f = values[:, j]
            full_tokens = int(np.sum(panels[full]["tokens"]))
            total = int(y["tokens"].sum())
            if (np.sum(y["answered"]) + np.sum(y["abstain"])) != table.n:
                raise ArithmeticError("Incorrect number of responses")
            rankings.append(
                dict(
                    label=key[0],
                    pct=key[1],
                    n=table.n,
                    f1=f[0],
                    lo=np.quantile(f[1:], 0.025),
                    hi=np.quantile(f[1:], 0.975),
                    **summary,
                    purchases=int(y["calls"].sum()),
                    upgrades=int(y["extra"].sum()),
                    answers=int(y["answered"].sum()),
                    total_tokens=total,
                    input_share=total / full_tokens,
                    output_tokens=int(y["output"].sum()),
                    total_seconds=y["seconds"].sum(),
                    time_share=y["seconds"].sum() / panels[full]["seconds"].sum(),
                )
            )
    return rankings, frontier, contrast
