"""Exploratory separation of the two conditioning variables and actual answer counts."""

import numpy as np
from common import OUTPUT, save_csv

from . import held, selection, summary, writer
from .profiles import NAMES


def measure(array, idx, w, use, label, options, metric):
    chosen = summary.gather(array, idx)
    gap = options - chosen[:, None]
    k = gap.mean(axis=0).argmin()
    gain = gap.mean(axis=0)[k]
    low, high = np.quantile((w @ gap).min(axis=1), [0.025, 0.975])
    return dict(
        use=use,
        metric=metric,
        rival=label,
        rival_options=options.shape[1],
        joint_pct=chosen.mean() * (-1 if metric != "preference" else 1),
        rival_pct=options[:, k].mean() * (-1 if metric != "preference" else 1),
        gain_pp=gain,
        lower=low,
        upper=high,
    )


def compare(a, choice, w):
    rows = []
    for j, k in enumerate(NAMES):
        for metric, num in (
            ("preference", None),
            ("answer", "full_correct"),
            ("verified", "full_strict"),
            ("early_verified", "early_strict"),
            ("prefix_verified", "prefix_strict"),
        ):
            if num is None:
                x = {f: t["loss"][:, :, j] * 100 for f, t in a.items()}
            else:
                x = {f: -100 * t[num] / t["questions"] for f, t in a.items()}
            by_f = {f: summary.indexing(a[f]["loss"][:, :, j], choice[f][:, j, :]) for f in a}
            idx = by_f["ode"]
            tests = {
                rule: summary.gather(x["ode"], idx[rule])[:, None]
                for rule in ("fixed", "content", "purpose")
            }
            tests["any_fixed_ode"] = x["ode"]
            tests["direct_joint"] = summary.gather(x["direct"], by_f["direct"]["joint"])[:, None]
            tests["static"] = np.column_stack(
                [summary.contenders(f, x[f], by_f[f])[0] for f in ("direct", "tree")]
            )
            for name, options in tests.items():
                rows.append(measure(x["ode"], idx["joint"], w, k, name, options, metric))
    return rows


def confirm(rows):
    import csv

    with (OUTPUT / "machine-comparisons.csv").open(newline="") as stream:
        primary = {(r["use"], r["comparison"]): r for r in csv.DictReader(stream)}
    tests = dict(any_fixed_ode="best_fixed_ode", static="best_static")
    for r in rows:
        if r["metric"] == "preference" and r["rival"] in tests:
            ref = primary[r["use"], tests[r["rival"]]]
            for key in ("joint_pct", "rival_pct", "gain_pp", "lower", "upper"):
                if not np.isclose(r[key], float(ref[key]), atol=1e-8, rtol=0):
                    raise ArithmeticError(f"Mismatch in {key}")


def main():
    held.sealed()
    a, groups = summary.data()
    choices = selection.selected()
    assert all(choices[f].shape == (135, 10, len(writer.RULES)) for f in a)
    rows = compare(a, choices, summary.weights(groups))
    confirm(rows)
    save_csv(OUTPUT / "machine-attribution.csv", rows)
    print("Verified", len(rows), "exploratory contrasts")


if __name__ == "__main__":
    main()
