"""Reopen the original measured stops and report all ordinary and oracle ceilings."""

import numpy as np

from .baobab import BILLS, DIAGNOSTIC, FLAGS, PANEL, TOL, WIDTH, intervals, replay
from .guten import check
from .sumac_data import table

CHECKS = (
    "quality",
    "cheap",
    "positive",
    "both",
    "joint",
    "pass_f1",
    "pass_source",
    "pass_late",
    "pass_hard",
)
QUALITY = ("f1", "source", "late", "hard")


def recover(stage, name, r):
    n = r["counts"][:, 0]
    valid = r["valid"]
    check(n[0] == PANEL and len(n) == 10001 and valid[0])
    check(np.array_equal(r["bills"], BILLS))
    checks = []
    old = table("cherry_" + stage + "_scores")
    counts = table("cherry_" + stage + "_joint")
    prior = table("cherry_" + stage + "_paired")
    for h, b in enumerate(BILLS):
        sample = r["samples"][:, h]
        bill = sample[:, 0]
        check(np.array_equal(bill, np.minimum(r["events"], n * b // PANEL)))

        def target(j, b=b):
            return j["kind"] == name and int(j["allowance"]) == b

        (s,) = filter(target, old)
        scores = np.array([float(s[k]) for k in QUALITY])
        discrepancy = abs(scores - sample[0, 1:5]).max()
        check(discrepancy <= 1e-10)
        (pair,) = [
            a
            for a in prior
            if a["role"] == name + "_" + str(b)
            and a["against"] == "mixture"
            and a["metric"] == "f1"
        ]
        diff = 100 * (sample[:, 1] - sample[:, 5])
        limits = np.quantile(diff[1:], [0.025, 0.975])
        err = abs(np.r_[diff[0], limits] - [float(pair[k]) for k in ("delta", "lo", "hi")]).max()
        check(err <= 1e-8)
        for t, e in enumerate(TOL):
            (q,) = [a for a in counts if target(a) and float(a["tolerance"]) == e]
            a = r["aggregate"][t, :, b]
            check(int(q["draws"]) == len(n) - 1 and int(q["defined"]) == int(valid[1:].sum()))
            check(
                all(int(q[m]) == a[FLAGS.index(m)] for m in CHECKS),
                f"{name} {b} {e} checks {a} {q}",
            )
            checks.append(
                dict(
                    stage=stage,
                    kind=name,
                    allowance=b,
                    tolerance=e,
                    maximum_score_error=discrepancy,
                    maximum_gain_error=err,
                    pass_counts=len(CHECKS),
                    joint=int(q["joint"]),
                )
            )
    return checks


def short(x):
    if not len(x):
        return ("", "", "")
    check(np.isfinite(x).all())
    return tuple(np.quantile(x, [0.025, 0.5, 0.975]).tolist())


def reports(stage, name, r):
    check(replay(r))
    checks = recover(stage, name, r)
    valid = r["valid"][1:]
    total = len(valid)
    defined = int(valid.sum())
    counts = r["aggregate"]
    joint = FLAGS.index("joint")
    table_rows = []
    stops = []
    for t, e in enumerate(TOL):
        base = dict(stage=stage, kind=name, tolerance=e)
        trace = r["trace"][:, t]
        best = int(np.argmax(counts[t, joint]))
        a = r["possible"][1:, t].sum(0)
        qlow, med, qhigh = short(
            100 * np.maximum(0, trace[1:, DIAGNOSTIC.index("best_gap")][valid])
        )
        s = trace[1:, DIAGNOSTIC.index("price_slack")][valid]
        slo, smid, shi = short(s[np.isfinite(s)])
        mask = r["observed"][t, joint]
        at = np.flatnonzero(mask)
        union = r["ordinary"]
        idx = union[(union[:, 1] == t) & (union[:, 0] != 0), 0]
        integer = len(np.unique(idx))
        check(int(counts[t, joint, best]) <= integer <= int(a[joint]))
        info = dict(
            draws=total,
            defined=defined,
            prefixes=int(r["events"][0] + 1),
            eligible=int(mask.sum()),
            initial=int(at[0]) if len(at) else "",
            final=int(at[-1]) if len(at) else "",
            price_cap=int(trace[0, DIAGNOSTIC.index("price_cap")]),
            peak=best,
            common=int(counts[t, joint, best]),
            scaled_oracle=integer,
            observed_1535=int(mask[min(len(mask) - 1, 1535)]),
            draws_1535=int(counts[t, joint, 1535]),
            required_point=100 * max(0.0, trace[0, DIAGNOSTIC.index("best_gap")]),
            deficit_lo=qlow,
            deficit_median=med,
            deficit_hi=qhigh,
            slack_valid=int(np.isfinite(s).sum()),
            slack_lo=slo,
            slack_median=smid,
            slack_hi=shi,
        )
        table_rows.append({**base, **info, **dict(zip(FLAGS, a.tolist(), strict=True))})
        for i, k in enumerate(FLAGS):
            for lft, right in intervals(r["observed"][t, i]):
                stops.append(
                    dict(
                        **base, gate=k, first=int(lft), last=int(right - 1), count=int(right - lft)
                    )
                )
    return dict(history=checks, summary=table_rows, stops=stops)


def compact(r):
    """Public arrays retain every integer budget, with explicit column and tolerance labels."""
    bounds = np.arange(WIDTH + 1)
    check(r["aggregate"].shape == (2, len(FLAGS), len(bounds)))
    return dict(
        allowance=bounds, labels=np.array(FLAGS), tolerances=np.array(TOL), counts=r["aggregate"]
    )
