"""Whole-collection paired comparisons on the new exception panel only."""

import csv
from collections import defaultdict

import numpy as np
from common import OUTPUT, save_csv
from innovation_data import INDICES, ORDER
from innovation_run import ALL
from innovation_score import CHANGES, TABLE

STATIC = tuple(m for m in ALL if not m.endswith("_ode"))
RIVALS = {
    "global": ("zoom_ode",),
    "direct": ("local_direct",),
    "linear": ("local_linear",),
    "static": STATIC,
}
DRAWS = 10000


def data(path, key, columns):
    groups = defaultdict(list)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            groups[tuple(r[k] for k in key)].append(r)
    result = {}
    for k, rows in groups.items():
        assert tuple(int(r["index"]) for r in rows) == INDICES
        result[k] = {
            field: np.array([float(r[field] or 0) for r in rows]) for field in columns.split()
        }
    return result


def rates(table, w, num, denom, root=False):
    x = w @ table[num] / (w @ table[denom])
    return -100 * np.sqrt(x) if root else 100 * x


def contrasts(values, order, metric):
    sign = -1 if metric == "rrse" else 1
    rows = []
    for group, names in RIVALS.items():
        a = np.stack([values[n] for n in names])
        best = a.max(axis=0)
        diff = values["local_ode"] - best
        low, high = np.quantile(diff[1:], [0.025, 0.975])
        rows.append(
            dict(
                order=order,
                metric=metric,
                group=group,
                winner=names[a[:, 0].argmax()],
                selected_pct=sign * values["local_ode"][0],
                competitor_pct=sign * best[0],
                gain_pp=diff[0],
                lower=low,
                upper=high,
            )
        )
    return rows


def main():
    n = len(INDICES)
    w = np.vstack([np.ones(n), np.random.default_rng(582910).multinomial(n, np.ones(n) / n, DRAWS)])
    inputs = data(
        TABLE,
        ("order", "method"),
        "positions questions answers strict facts clauses matches occupied error_sq energy denials kept added sites support_bytes local_modes global_modes used",
    )
    edits = data(
        CHANGES,
        ("order", "subset", "method"),
        "count both both_verified changed original revised lost gained",
    )
    rows, trans, tests = [], [], []
    for order in ORDER:
        metrics = {
            "rrse": ("error_sq", "energy"),
            "facts": ("facts", "positions"),
            "wording": ("clauses", "positions"),
            "slots": ("matches", "occupied"),
            "answers": ("answers", "questions"),
            "strict": ("strict", "questions"),
        }
        scores = {key: {} for key in metrics}
        for m in (*ALL, "raw"):
            a = inputs[order, m]
            for key, (num, denom) in metrics.items():
                scores[key][m] = rates(a, w, num, denom, key == "rrse")
            rows.append(
                dict(
                    order=order,
                    method=m,
                    **{k + "_pct": v[m][0] * (-1 if k == "rrse" else 1) for k, v in scores.items()},
                    **{
                        k: int(a[k].sum())
                        for k in (
                            "positions",
                            "questions",
                            "facts",
                            "clauses",
                            "answers",
                            "strict",
                            "denials",
                            "kept",
                            "added",
                        )
                    },
                    **{
                        k + "_mean": a[k].mean()
                        for k in ("sites", "support_bytes", "global_modes", "local_modes", "used")
                    },
                )
            )
        for key, z in scores.items():
            tests.extend(contrasts(z, order, key))
        if order.startswith("edit") or order == "reworded":
            for label in ("edited", "unaffected") if order != "reworded" else ("paraphrase",):
                values = {}
                for m in (*ALL, "raw"):
                    d = edits[order, label, m]
                    values[m] = rates(d, w, "both_verified", "count")
                    trans.append(
                        dict(
                            order=order,
                            subset=label,
                            method=m,
                            **{k: int(v.sum()) for k, v in d.items()},
                            changed_pct=rates(d, w, "changed", "count")[0],
                            strict_pair_pct=values[m][0],
                        )
                    )
                tests.extend(contrasts(values, order, label + "_strict_pairs"))
    for stem, t in (("summary", rows), ("transitions", trans), ("comparisons", tests)):
        save_csv(OUTPUT / f"exception-{stem}.csv", t)
        print(stem, len(t))


if __name__ == "__main__":
    main()
