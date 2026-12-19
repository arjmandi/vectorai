"""What can equal weighting change? Use exact integer and rational counts."""

from fractions import Fraction
from math import lcm

import numpy as np

WIDTHS = (48, 112, 224)
METRICS = ("accuracy", "normalized", "available", "quartets", "paraphrase", "scope", "affirmative")
SEED = 681390
FIXED = ("gradient", "direct")


def check(ok, *why):
    if not ok:
        raise ValueError(why or "Invalid split comparison")


def mapping(primary, parts):
    first = {r["SampleID"]: i for i, r in enumerate(primary)}
    check(len(first) == len(primary) and len(parts) == 5)
    keys = set(primary[0])
    out = np.zeros(len(primary), "i")
    ledger = []
    seen = {}
    for i, part in enumerate(parts, 1):
        ids = set()
        label = set()
        group = set()
        for row in part:
            j = first[row["SampleID"]]
            check(not out[j] and set(primary[j]) == keys)
            check(all(row[k] == primary[j][k] for k in keys), "Mismatch", i, j)
            p = row["PassageID"]
            check(seen.setdefault(p, i) == i, "A passage crosses files", i)
            out[j] = i
            ids.add(p)
            label.add((row["sentence1"], row["sentence2"]))
            group.add((p, row["QuestionID"]))
        check(len(label) == len(part))
        ledger.append(
            dict(
                fold=i,
                passages=len(ids),
                items=len(part),
                groups=len(group),
                paired_columns=len(keys),
                changed=0,
            )
        )
    check((out > 0).all())
    pids = list(dict.fromkeys(r["PassageID"] for r in primary))
    check(sum(r["passages"] for r in ledger) == len(pids))
    return np.array([seen[p] for p in pids], "i"), ledger


def weight_bounds(sizes):
    n = sum(int(u) for u in sizes)
    m = len(sizes)
    check(m >= 2 and all(u > 0 for u in sizes))
    gap = sum(abs(Fraction(int(u), n) - Fraction(1, m)) for u in sizes) / 2
    return gap


def rates(x, n):
    """Use a common denominator to compute all fold totals, extrema and ties."""
    sizes = list(map(int, n))
    check(x.shape[0] == len(sizes) and x.ndim == 2 and x.dtype.kind in "iu")
    check(x.shape[1] > 0 and (x >= 0).all() and (x <= np.array(sizes)[:, None]).all())
    unit = lcm(*sizes)
    common = unit * len(sizes)
    a = x.astype(object).sum(0)
    b = np.array([unit // u for u in sizes], dtype=object) @ x.astype(object)
    cap = weight_bounds(sizes)
    d = sum(sizes)
    delta = b * d - a * common
    check((np.abs(delta) * cap.denominator <= cap.numerator * d * common).all())
    return a, b, d, common, cap


def describe(folds, count, values, names, menu):
    """Two frozen readers, plus a diagnostic maximum among previously assessed rivals."""
    n = len(folds)
    check(count.shape == (n, len(METRICS)) and values.shape == (n, 3, len(names), len(METRICS)))
    check((values >= 0).all() and (values <= count[:, None, None, :]).all())
    check(len(names) == len(set(names)) and set(folds) == set(range(1, 6)))
    check(set(menu) == set((*FIXED, "previous")) and all(len(menu[k]) == 1 for k in FIXED))
    size = np.stack([count[folds == i].sum(0) for i in range(1, 6)]).astype("i8")
    totals = np.stack([values[folds == i].sum(0) for i in range(1, 6)]).astype("i8")
    spread, frontier, per = [], [], []
    for z, label in enumerate(METRICS):
        if label == "normalized":
            continue
        den = size[:, z]
        cap = weight_bounds(den)
        spread.append(
            dict(
                metric=label,
                full=int(den.sum()),
                **{f"n_{i + 1}": int(v) for i, v in enumerate(den)},
                exact=str(cap),
                bound_pp=float(100 * cap),
            )
        )
        for j, width in enumerate(WIDTHS):
            x = totals[:, j, :, z]
            a, b, d, c, _ = rates(x, den)
            for role, eligible in menu.items():
                p = max(eligible, key=lambda i: a[i])
                q = max(eligible, key=lambda i: b[i])
                pooled = Fraction(a[p], d)
                mean = Fraction(b[q], c)
                check(abs(pooled - mean) <= cap)
                tag = dict(width=width, metric=label, role=role)
                row = dict(
                    **tag,
                    eligible=len(eligible),
                    full_winner=names[p],
                    fold_winner=names[q],
                    total=a[p],
                    n=d,
                    pooled_pct=float(pooled * 100),
                    equal_pct=float(mean * 100),
                    shift_pp=float(100 * (mean - pooled)),
                    bound_pp=float(100 * cap),
                    max_possible=float(100 * min(1, pooled + cap)),
                )
                frontier.append(row)
                for i in range(5):
                    per.append(
                        dict(
                            **tag,
                            fold=i + 1,
                            method=names[p],
                            correct=x[i, p],
                            n=den[i],
                            pct=100 * x[i, p] / den[i],
                        )
                    )
    return dict(bound=spread, totals=frontier, files=per)


def uncertainty(folds, counts, values, draws=10000):
    """Local contrast only. Retain the paired question structure inside each passage."""
    check(values.shape == (len(folds), 3, 2, len(METRICS)))
    rng = np.random.default_rng(SEED)
    summary = []
    for f in range(6):
        live = folds == f if f else np.ones(len(folds), bool)
        n = int(live.sum())
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype("d")
        w = np.vstack((np.ones(n), w))
        for z, label in enumerate(METRICS):
            if label == "normalized":
                continue
            c = counts[live, z].astype("d")
            denom = w @ c
            check(np.all(denom > 0))
            b = values[live, :, :, z].astype("d")
            diff = 100 * (w @ (b[:, :, 0] - b[:, :, 1])) / denom[:, None]
            for j, width in enumerate(WIDTHS):
                d = diff[1:, j]
                lo, hi, left, right = np.quantile(d, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
                summary.append(
                    dict(
                        fold=f,
                        passages=n,
                        metric=label,
                        width=width,
                        n=int(denom[0]),
                        gradient=int(b[:, j, 0].sum()),
                        direct=int(b[:, j, 1].sum()),
                        delta_pp=diff[0, j],
                        lo=lo,
                        hi=hi,
                        low_three=left,
                        high_three=right,
                        draws=draws,
                    )
                )
    return summary
