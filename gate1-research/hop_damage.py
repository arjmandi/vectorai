"""Audit damaged evidence by unique row, and compare rates on the same components."""

import csv
import json
from collections import Counter

import numpy as np
from qa_report import DRAWS, draws
from surface_fit import ROOT

from common import digest, save_json, verify

SEED = 160385
METRICS = ("original", "step", "evidence", "located_exact", "paragraph", "chain", "whole")
RATES = ("floor", "fixed")


def rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def incidence(record):
    bad = {}
    covered = {}
    for step in record["trace"]:
        k = step["step"]
        windows = step["windows"]
        if not windows:
            raise ValueError("No support")
        before = {j for w in windows for j in w["initial"]}
        after = {j for w in windows for j in w["final"]}
        if {t["position"] for t in step["differences"]} != before | after:
            raise ValueError("Changed incidence")
        if int(any(not w["final"] for w in windows)) != step["evidence"]:
            raise ValueError("Changed neighborhood")
        for t in step["differences"]:
            j = t["position"]
            if int(j in before) != t["initial_error"] or int(j in after) != t["final_error"]:
                raise ValueError("Changed phase")
            if j in bad and t != bad[j]:
                raise ValueError("Same location has different readings")
            bad[j] = t
            covered.setdefault(j, set()).add(k)
    return bad, covered


def audit(stem, events):
    src = ROOT / (stem + "-witness.json")
    y = json.loads(src.read_text())
    verify(ROOT / (stem + "-audit.json"), y["source"])
    if not y["missing_only"]:
        raise ValueError("Expected held replay")
    expected = {(i, k) for (i, k), t in events["field"].items() if k and not int(t["evidence"])}
    found = set()
    stats = {}
    failures = []
    peak = 0
    count = 0
    for group in y["records"]:
        i = group["i"]
        arms = group["arms"]
        trace = {t["arm"]: t for t in group["cases"]}
        if set(arms.values()) != set(trace) or len(trace) != len(group["cases"]):
            raise ValueError("Bad comparison arms")
        if set(arms) != {"field", y["steps_rival"], "selector"}:
            raise ValueError("Wrong policies")
        count += len(trace)
        peak = max(peak, *(t["peak"] for t in trace.values()))
        for k in group["steps"]:
            if (i, k) in found:
                raise ValueError("Duplicate event")
            found.add((i, k))
        for arm, key in arms.items():
            ctr = stats.setdefault(arm, Counter())
            data = trace[key]
            if [x["step"] for x in data["trace"]] != group["steps"]:
                raise ValueError("Misaligned steps")
            t, covered = incidence(data)
            ctr["distinct"] += len(t)
            for s in data["trace"]:
                r = events[arm][i, s["step"]]
                if int(r["verified"]) != s["verified"] or int(r["evidence"]) != s["evidence"]:
                    raise ValueError("Missing or changed response")
                ctr["steps"] += 1
                ctr["incidences"] += len(s["differences"])
                ctr["intact"] += s["evidence"]
                ctr["verified"] += s["verified"]
                ctr["without_raw"] += 1 - int(r["raw"])
                ctr["exact_and_located"] += int(r["exact"]) * int(r["located"])
                ctr["whole_source_neighborhood"] += group["teacher"][
                    group["steps"].index(s["step"])
                ]
                ctr["min_repairs"] += min(len(x["final"]) for x in s["windows"])
            for j, z in t.items():
                ctr["before_only"] += int(not z["final_error"])
                ctr["after_only"] += int(not z["initial_error"])
                ctr["retained"] += int(z["initial"] == z["read"])
                ctr["outside"] += 1 - z["region"]
                ctr["both_match"] += z["compatible"] * z["initial_allowed"]
                ctr["no_signs"] += int(z["signs"] == 0)
                ctr["multiple"] += int(z["alternatives"] > 1)
                ctr["inconsistent"] += 1 - z["compatible"]
                ctr["forbidden_choice"] += 1 - z["initial_allowed"]
                if arm == "field" and not z["compatible"] * z["initial_allowed"]:
                    failures.append(dict(i=i, steps=sorted(covered[j]), **z))
    if count != y["replays"] or expected != found or len(found) != y["steps"]:
        raise ValueError("Partial audit")
    return dict(
        records=len(y["records"]),
        replays=count,
        peak=peak,
        stats=stats,
        special=failures,
        proof=digest(src),
    )


def event_tables(stem):
    readers = {}
    for e in rows(ROOT / (stem + "-events.csv")):
        who = e["method"]
        key = int(e["i"]), int(e["k"])
        r = readers.setdefault(who, {})
        if key in r:
            raise ValueError("Duplicate outcome")
        r[key] = e
    if len(readers) != 19 or any(
        len(r) != 114 or r.keys() != readers["field"].keys() for r in readers.values()
    ):
        raise ValueError("Missing outcome")
    return readers


def outcome(row, metric):
    k = int(row["k"])
    if metric == "original":
        return int(row["verified"]) if not k else None
    if not k:
        return None
    if metric == "step":
        return int(row["verified"])
    if metric == "evidence":
        return int(row["evidence"])
    if metric == "paragraph":
        return int(row["whole"])
    if metric == "located_exact":
        return int(row["located"]) * int(row["exact"])
    if metric == "chain":
        return int(row["verified"])
    if metric == "whole":
        return int(row["whole"])
    raise KeyError(metric)


def mapping(events, metric):
    ans = {}
    for (i, k), r in events.items():
        val = outcome(r, metric)
        if val is None:
            continue
        idx = (i, 0) if metric in ("chain", "whole") else (i, k)
        ans[idx] = min(val, ans.get(idx, 1))
    return ans


def compare(rates):
    low, high = rates
    if low.keys() != high.keys():
        raise ValueError("Unmatched cases")
    for k in low:
        if any(low[k][t] != high[k][t] for t in ("i", "k", "group", "raw", "task")):
            raise ValueError("Changed source or reference")
    out = {}
    for metric in METRICS:
        x, y = [mapping(r, metric) for r in rates]
        ids = sorted(x)
        groups = [int(low[k]["group"]) for k in ids]
        if len(set(groups)) != 19 or x.keys() != y.keys():
            raise ValueError("Wrong components")
        a = np.array([x[k] for k in ids])
        b = np.array([y[k] for k in ids])
        w = draws(groups, SEED)
        d = 100 * (w @ (b - a)) / w.sum(1)
        alpha = 0.025 / len(METRICS)
        lo, hi, L, U = np.quantile(d[1:], [0.025, 0.975, alpha, 1 - alpha])
        out[metric] = dict(
            n=len(ids),
            floor=int(a.sum()),
            fixed=int(b.sum()),
            added=[k for k in ids if x[k] < y[k]],
            lost=[k for k in ids if x[k] > y[k]],
            gain=d[0],
            lo=lo,
            hi=hi,
            sim_lo=L,
            sim_hi=U,
        )
    return out


def main():
    stems = ["hop-held-" + k for k in RATES]
    tables = [event_tables(s) for s in stems]
    proofs = {k: audit(s, t) for k, s, t in zip(RATES, stems, tables, strict=True)}
    data = compare([t["field"] for t in tables])
    save_json(
        ROOT / "hop-damage.json",
        dict(
            witness=proofs,
            contrasts=data,
            seed=SEED,
            draws=DRAWS,
            family=len(METRICS),
            sources={k: digest(ROOT / (k + "-events.csv")) for k in stems},
        ),
    )
    print("verified", len(data), [proofs[k]["replays"] for k in RATES])


if __name__ == "__main__":
    main()
