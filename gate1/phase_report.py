"""Paired uncertainty and growth from whole randomly constructed documents."""

import csv
from collections import defaultdict

import numpy as np
from common import OUTPUT, save_csv
from phase_data import EXTENTS, ORDERS, REPEATS
from phase_fit import CAPS, methods
from phase_score import CHANGES, TABLE

DRAWS = 10000


def group(file, keys, fields):
    records = defaultdict(list)
    with file.open(newline="") as stream:
        for item in csv.DictReader(stream):
            records[tuple(item[k] for k in keys)].append(item)
    arrays = {}
    for key, rows in records.items():
        assert [int(r["index"]) for r in rows] == list(range(REPEATS))
        arrays[key] = {c: np.array([float(r[c]) for r in rows]) for c in fields.split()}
    return arrays


def metrics(a):
    s = {k: float(v.sum()) for k, v in a.items()}
    return dict(
        positions=int(s["positions"]),
        questions=int(s["questions"]),
        mean_bytes=s["utf8"] / REPEATS,
        percent_cap=100 * s["cap"] / s["utf8"],
        modes=int(s["modes"] / REPEATS),
        rrse_pct=100 * np.sqrt(s["error_sq"] / s["energy"]),
        energy_pct=100 * s["captured_sq"] / s["energy"],
        facts=int(s["facts"]),
        clauses=int(s["clauses"]),
        answer_count=int(s["answers"]),
        strict_count=int(s["strict"]),
        facts_pct=100 * s["facts"] / s["positions"],
        wording_pct=100 * s["clauses"] / s["positions"],
        words_pct=100 * s["matches"] / s["occupied"],
        answer_pct=100 * s["answers"] / s["questions"],
        strict_pct=100 * s["strict"] / s["questions"],
        denials=int(s["denials"]),
        denial_kept=int(s["kept"]),
        denial_added=int(s["added"]),
        role_pct=300 * s["roles"] / s["questions"],
        negation_pct=300 * s["negation"] / s["questions"],
        composition_pct=300 * s["composition"] / s["questions"],
    )


def measure(v, metric, w):
    if metric == "rrse":
        return -100 * np.sqrt((w @ v["error_sq"]) / (w @ v["energy"]))
    key = "questions" if metric == "strict" else "positions"
    return 100 * (w @ v[metric]) / (w @ v[key])


def compare(mode, n, cap, values, metric, label, rivals):
    alt = np.stack([values[k] for k in rivals])
    wins = alt.argmax(axis=0)
    best = alt.max(axis=0)
    differences = values["zoom_ode"] - best
    lo, hi = np.quantile(differences[1:], [0.025, 0.975])
    sign = -1 if metric == "rrse" else 1
    return dict(
        order=mode,
        scenes=n,
        cap=cap,
        metric=metric,
        comparison=label,
        best=rivals[wins[0]],
        candidate_pct=sign * values["zoom_ode"][0],
        rival_pct=sign * best[0],
        gain_pp=differences[0],
        lower=lo,
        upper=hi,
    )


def main():
    fields = "positions questions utf8 cap modes error_sq energy captured_sq facts clauses matches occupied answers strict denials kept added roles negation composition"
    records = group(TABLE, ("order", "scenes", "cap", "method"), fields)
    rows, tests, counts, limits = [], [], [], []
    weights = np.vstack(
        [
            np.ones(REPEATS),
            np.random.default_rng(82345).multinomial(REPEATS, np.full(REPEATS, 1 / REPEATS), DRAWS),
        ]
    )
    for (mode, n, c, m), a in records.items():
        rows.append(dict(order=mode, scenes=int(n), cap=int(c), method=m, **metrics(a)))
    for order in ORDERS:
        for n in EXTENTS if order in ORDERS[:2] else (420,):
            for cap in CAPS if n == 420 else (1024,):
                candidates = methods(cap)
                for metric in ("rrse", "facts", "strict", "clauses"):
                    values = {
                        m: measure(records[order, str(n), str(cap), m], metric, weights)
                        for m in candidates
                    }
                    groups = {
                        "matched": ["zoom_direct"],
                        "linear": ["zoom_linear"],
                        "static": [k for k in candidates if not k.endswith("ode")],
                    }
                    if cap == 2048:
                        groups["state_only"] = ["state_ode"]
                    if order == "structured":
                        values["reordered"] = measure(
                            records["reordered", str(n), str(cap), "zoom_ode"], metric, weights
                        )
                        groups["reordered"] = ["reordered"]
                    for group_name, group_methods in groups.items():
                        tests.append(
                            compare(order, n, cap, values, metric, group_name, group_methods)
                        )
    for mode in ORDERS[:2]:
        for m in methods(1024):
            scores = [
                r for r in rows if r["order"] == mode and r["method"] == m and r["cap"] == 1024
            ]
            assert len(scores) == len(EXTENTS)
            eligible = [
                r["scenes"] * 9 for r in scores if min(r["facts_pct"], r["strict_pct"]) >= 90
            ]
            limits.append(
                dict(
                    order=mode,
                    method=m,
                    cap=1024,
                    passing_lengths=" ".join(map(str, eligible)),
                    max_passing=max(eligible) if eligible else "none",
                )
            )
    changes = group(CHANGES, ("method", "cap", "subset"), "count changed both both_verified")
    for (m, cap, label), g in changes.items():
        results = {k: int(v.sum()) for k, v in g.items()}
        for k in ("changed", "both", "both_verified"):
            results[k + "_pct"] = 100 * results[k] / results["count"]
        counts.append(dict(subset=label, cap=cap, method=m, **results))
    for name, data in (
        ("summary", rows),
        ("comparisons", tests),
        ("capacity", limits),
        ("edits", counts),
    ):
        save_csv(OUTPUT / f"phase-{name}.csv", data)
        print(name, len(data))


if __name__ == "__main__":
    main()
