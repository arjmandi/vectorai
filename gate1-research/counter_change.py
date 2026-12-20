"""Paired rate transitions. Requires both completed date panels."""

import argparse
import json

import numpy as np
from counter_report import ALL, PRIMARY, RATES, RIVALS, SIDES, arm, collect, pair, weigh
from qa_report import draws
from surface_fit import ROOT

from common import digest, save_csv, save_json

SEED = 259716


def vector(row, name):
    a, b = [arm(row["sides"][s], name) for s in SIDES]
    flags = list(zip(a["trace"], b["trace"], strict=True))
    assert all(x["qid"] == y["qid"] for x, y in flags)
    return dict(
        both=[bool(x["verified"] * y["verified"]) for x, y in flags],
        edited_both=[bool(x * y) for x, y in zip(a["edits"], b["edits"], strict=True)],
        **{
            f"raw_{level}": [bool(x["levels"][j] * y["levels"][j]) for x, y in flags]
            for j, level in enumerate((48, 112, 224))
        },
    )


def record(before, after, m):
    if any(before[k] != after[k] for k in ("i", "n", "group", "positions", "targets", "questions")):
        raise ValueError("Membership changed")
    a, b = vector(before, m), vector(after, m)
    out = {}
    for k in a:
        x, y = np.array(a[k]), np.array(b[k])
        out[k] = dict(
            kept=int((x & y).sum()),
            lost=int((x & ~y).sum()),
            gained=int((~x & y).sum()),
            neither=int((~x & ~y).sum()),
        )
    return out


def describe(delta):
    a = 0.025 / (len(PRIMARY) * 3)
    p = np.quantile(delta[1:], [0.025, 0.975, a, 1 - a])
    return dict(change=delta[0], lo=p[0], hi=p[1], sim_lo=p[2], sim_hi=p[3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    files = [ROOT / f"counter-held-{c}-audit.json" for c in RATES]
    if any(json.loads(f.read_text())["packets"] != 1360 for f in files):
        raise ValueError("Complete both panels first")
    lo, hi = [collect(c, archived=args.archived) for c in RATES]
    if len(lo) != len(hi) or len(lo) != 34:
        raise ValueError("Not a full set")
    w = draws([x["group"] for x in lo], SEED)
    values = []
    for src in (lo, hi):
        values.append({m: weigh([pair(r, m) for r in src], w)[0] for m in ALL})
    transitions = []
    for m in ALL:
        seq = [record(a, b, m) for a, b in zip(lo, hi, strict=True)]
        for k, r in seq[0].items():
            counts = {key: sum(t[k][key] for t in seq) for key in r}
            total = sum(counts.values())
            if not np.isclose((counts["kept"] + counts["lost"]) * 100 / total, values[0][m][k][0]):
                raise ValueError("Lower score differs")
            if not np.isclose(
                (counts["kept"] + counts["gained"]) * 100 / total, values[1][m][k][0]
            ):
                raise ValueError("Higher score differs")
            if m == "teacher" and counts["lost"] + counts["gained"]:
                raise ValueError("Uncompressed result changed")
            transitions.append(dict(method=m, metric=k, **counts))
    checks = []
    for metric in PRIMARY:
        sign = -1.0 if metric == "rrse" else 1.0
        t, u = [sign * v["field"][metric] for v in values]
        a, b = [np.max([sign * v[k][metric] for k in RIVALS], axis=0) for v in values]
        for name, x, y in (("field", t, u), ("rival", a, b), ("margin", t - a, u - b)):
            checks.append(
                dict(metric=metric, policy=name, lower=x[0], higher=y[0], **describe(y - x))
            )
    save_csv(ROOT / "counter-change.csv", transitions)
    save_json(
        ROOT / "counter-change.json", dict(files=list(map(digest, files)), seed=SEED, checks=checks)
    )


if __name__ == "__main__":
    main()
