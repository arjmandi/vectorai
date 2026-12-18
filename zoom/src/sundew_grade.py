"""Joint uncertainty in price and performance. No policy selection in this study."""

import numpy as np

from .guten import check
from .mango_grade import QUALITY
from .mango_stats import DRAWS, SEED, envelope
from .mint_grade import selection
from .nectarine_grade import reallocate
from .sundew import BILLS, EPS, GAP, PANEL

STRICT = 1775
ALLOW = (*BILLS, STRICT)


def roles(b):
    return [
        "primary" if b == 1535 else "primary_" + str(b),
        "tolerant_overall_" + str(b),
        "strict_overall_" + str(b),
        "raw_original_" + str(b),
        "earlier_original_" + str(b),
    ]


def assignments(study, x, w, counts, panel, anchor):
    labels = list(selection(x))
    plans = selection(x)
    actions = []
    chosen = []
    work = []
    mix = []
    for b in ALLOW:
        spent = counts[:, 0].astype(int) * b // PANEL
        work.append(spent)
        mix.append(envelope(panel, spent / counts[:, 0])[2])
        for role in roles(b):
            j = labels.index(role)
            i, k = plans[role]
            check(k == b)
            pairs, *_ = reallocate(study, i, b, w, counts, x["values"][j])
            answer, bill = pairs[0]
            check(np.array_equal(bill, spent))
            actions.append(answer)
            chosen.append(i)
    return dict(
        answer=np.stack(actions),
        chosen=np.array(chosen),
        work=np.stack(work),
        mix=np.stack(mix),
        anchor=w @ anchor[:, :4],
    )


def limits(x, use):
    v = x[1:][use[1:]]
    check(np.isfinite(v).all() and use[0])
    lo, median, hi = np.quantile(v, [0.025, 0.5, 0.975])
    return x[0], lo, median, hi


def packages(reference, observed, bills, same, costs, cap, tolerance):
    """Separate the three requirements. Never define a joint result with a missing group."""
    deficit = reference - observed
    needed = np.maximum(0.0, deficit.max(1))
    ratio = costs / bills
    gain = observed[:, 0] - same
    quality = needed <= tolerance + 1e-12
    cheap = ratio >= 2 - 1e-10
    paired = gain > 1e-12
    scores = dict(ratio=ratio, gain=100 * gain, needed=100 * needed)
    checks = dict(
        quality=quality,
        cheap=cheap,
        positive=paired,
        both=quality & cheap,
        joint=quality & cheap & paired,
    )
    for k, key in enumerate(QUALITY):
        scores["loss_" + key] = 100 * deficit[:, k]
        checks["pass_" + key] = deficit[:, k] <= tolerance + 1e-12
    if cap is not None:
        scores["maximum"] = 100 * cap
        scores["room"] = 100 * (cap - needed)
        checks["positive_room"] = cap > needed + 1e-10
        defined = np.isfinite(needed)
        check(not np.any(defined & cheap & (cap < tolerance - GAP)))
        check(not np.any(defined & ~cheap & (cap > tolerance + GAP)))
    return scores, checks


def summarize(stage, record, data, history):
    valid = record["valid"]
    count = record["counts"]
    div = np.where(count > 0, count, np.nan)
    ref = data["anchor"] / div
    check(len(div) == DRAWS + 1 and valid[0])
    price = record["programs"][:, :, 19]
    paired = {r["role"]: r for r in history if r["metric"] == "f1" and r["against"] == "mixture"}
    discrete = []
    curves = []
    k = 0
    for j, b in enumerate(ALLOW):
        bill = data["work"][j] / count[:, 0]
        check(np.array_equal(data["work"][j], count[:, 0] * b // PANEL))
        if b in BILLS:
            cap = price[:, j + len(EPS)]
            check(np.array_equal(2 * bill, record["limits"][:, j + len(EPS)]))
        else:
            cap = None
        for role in roles(b):
            y = data["answer"][k] / div
            before = paired[role]
            check(int(before["index"]) == data["chosen"][k])
            gain = 100 * (y[:, 0] - data["mix"][j])
            dlo, dhi = np.quantile(gain[1:], [0.025, 0.975])
            for v, key in ((dlo, "lo"), (dhi, "hi"), (gain[0], "delta")):
                check(abs(v - float(before[key])) < 1e-8)
            for i, eps in enumerate(EPS):
                scores, checks = packages(ref, y, bill, data["mix"][j], price[:, i], cap, eps)
                base = dict(
                    stage=stage,
                    role=role,
                    index=int(data["chosen"][k]),
                    allowance=b,
                    tolerance=eps,
                    draws=DRAWS,
                    defined=int(valid.sum() - 1),
                    seed=SEED,
                )
                flags = {}
                for label, flag in checks.items():
                    flags[label] = int(flag[0])
                    flags[label + "_draws"] = int(flag[1:][valid[1:]].sum())
                discrete.append({**base, **flags})
                for name, values in scores.items():
                    observed, lo, median, hi = limits(values, valid)
                    curves.append(
                        dict(**base, metric=name, observed=observed, lo=lo, median=median, hi=hi)
                    )
            k += 1
    check(k == len(data["answer"]))
    return discrete, curves
