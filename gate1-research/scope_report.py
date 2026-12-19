"""Paired source-level comparison over complete quartets only. Never inspect a partial panel."""

import argparse
import json
from collections import Counter

import numpy as np
from qa_report import draws, gain
from scope_fit import ALL, DIRECT, ELIGIBLE, METHOD, RATES, SEARCH
from scope_sources import SPEC, VERSIONS
from scope_trial import checked, names
from surface_fit import ROOT

from common import save_csv, save_json

PRIMARY = (
    "rrse",
    "correct",
    "support",
    "binding_verified",
    "binding_four",
    "neural_verified",
    "neural_four",
    "binding_48",
    "binding_112",
    "binding_224",
    "zoom_mean",
)
DRAWS = 10000
SEED = 905501
ADJUST = len(RATES) * len(PRIMARY)
HEADS = ("binding", "neural")
METHODS = (*ALL, "selector", "teacher")


def arm(side, key):
    if key == "teacher":
        return side[key]
    return side["outcomes"][side["selected"] if key == "selector" else key]


def counts(row, key):
    sides = [row["sides"][v] for v in VERSIONS]
    readings = [arm(s, key) for s in sides]

    def total(k):
        return sum(a[k] for a in readings)

    score = dict(
        i=row["i"],
        method=key,
        records=4,
        questions=8,
        pieces=total("n"),
        sse=total("sse"),
        center=sum(s["center"] for s in sides),
        energy=sum(s["energy"] for s in sides),
    )
    for k in (
        "correct",
        "support",
        "subject",
        "aux",
        "adv",
        "next",
        "relation",
        "lost",
        "added",
        "negative",
        "literal",
    ):
        score[k] = total(k)
    for k in ("first_support", "first_correct"):
        score[k] = total(k) if "first_support" in readings[0] else -1
    for head in HEADS:
        for k in ("verified", "both", 48, 112, 224):
            term = f"{head}_{k}"
            score[term] = total(term)
        score[head + "_four"] = int(score[head + "_verified"] == 8)
        for k in ("exact", "located", "present"):
            score[f"{head}_{k}"] = sum(r[k] for a in readings for r in a[head])
        for j, name in enumerate(("negative", "positive")):
            score[f"{head}_{name}"] = sum(a[head][j]["verified"] for a in readings)
    return score


def summary(items, w):
    cols = {
        k: w @ np.array([a[k] for a in items], dtype=float)
        for k in items[0]
        if k not in ("i", "method")
    }
    stats = {
        "rrse": 100 * np.sqrt(cols["sse"] / cols["center"]),
        "raw_error": 100 * np.sqrt(cols["sse"] / cols["energy"]),
    }

    def pct(k, den):
        stats[k] = 100 * cols[k] / den

    pct("correct", cols["pieces"])
    for k in ("support", "subject", "aux", "adv", "next", "relation", "literal"):
        pct(k, cols["records"])
    for head in HEADS:
        for k in ("verified", "exact", "located", "present", 48, 112, 224):
            pct(f"{head}_{k}", cols["questions"])
        for k in ("both", "negative", "positive"):
            pct(f"{head}_{k}", cols["records"])
        pct(head + "_four", w.sum(1))
    stats["zoom_mean"] = sum(stats[f"binding_{k}"] for k in (48, 112, 224)) / 3
    sums = dict(method=items[0]["method"], sources=len(items))
    for k, v in cols.items():
        sums[k] = (
            float(v[0]) if k in ("sse", "center", "energy") else ("" if v[0] < 0 else int(v[0]))
        )
    for k in ("rrse", "raw_error", "zoom_mean"):
        sums[k] = float(stats[k][0])
    return stats, sums


def cost(seq, key):
    sides = [r["sides"][v] for r in seq for v in VERSIONS]
    selected = [arm(s, key) for s in sides]
    groups = [[arm(s, k)["write"] for k in (DIRECT if key == "selector" else [key])] for s in sides]
    ledger = Counter(header=0, regions=0, signs=0, rounding=0, body=0, padding=0)
    for row in selected:
        r = row["write"]["rate"]
        for k in ledger:
            ledger[k] += r.get(k, 0)
    paid = 4 * sum(r["cap"] for r in seq)
    if (
        8 * paid
        != 8 * sum(ledger[k] for k in ("header", "regions", "body", "padding"))
        + ledger["signs"]
        + ledger["rounding"]
    ):
        raise ValueError("Rate violation")
    out = dict(
        method=key,
        records=len(selected),
        total_bytes=paid,
        **dict(ledger),
        write_s=sum(
            sum(t["fit_s"] for t in group) + max(t["pre_s"] for t in group) for group in groups
        ),
        separate_s=sum(t["write_s"] for group in groups for t in group),
    )
    for k in ("calls", "unused", "solve_s", "read_s", "wall_s", "lex_s", "bind_s", "qa_s"):
        out[k] = sum(r[k] for r in selected)
    out.update(
        peak=max(r["peak"] for r in selected),
        peak_mlx=max(r["peak_mlx"] for r in selected),
        p95_read_s=float(np.quantile([r["read_s"] for r in selected], 0.95)),
    )
    return out


def disagreement(seq, key, head):
    cross = Counter(
        both=0, field_only=0, direct_only=0, neither=0, exclusive=0, teacher=0, lost=0, gained=0
    )
    examples = {}
    for row in seq:
        for v in VERSIONS:
            side = row["sides"][v]
            for j in (0, 1):

                def hit(k, side=side, j=j):
                    return arm(side, k)[head][j]["verified"]

                field, direct = hit(METHOD), hit(key)
                pair = (
                    ("both" if direct else "field_only")
                    if field
                    else ("direct_only" if direct else "neither")
                )
                cross[pair] += 1
                cross["exclusive"] += int(field and not any(hit(k) for k in ELIGIBLE))
                cross["teacher"] += hit("teacher")
                cross["lost"] += hit("teacher") * (1 - field)
                cross["gained"] += (1 - hit("teacher")) * field
                if pair not in examples:
                    examples[pair] = dict(
                        i=row["i"],
                        version=v,
                        question=j,
                        field=arm(side, METHOD)[head][j],
                        direct=arm(side, key)[head][j],
                        teacher=arm(side, "teacher")[head][j],
                        error=arm(side, METHOD)["failure"],
                    )
    return dict(rival=key, table=dict(cross), examples=examples)


def aggregate(seq, cap):
    seed = SEED + RATES.index(cap)
    w = draws([r["group"] for r in seq], seed)
    assert w.shape == (DRAWS + 1, len(seq))
    summaries = []
    table = []
    metrics = {}
    for key in METHODS:
        entries = [counts(r, key) for r in seq]
        table.extend(entries)
        metrics[key], total = summary(entries, w)
        summaries.append(total)
    tests = []
    rivals = {}
    for k in metrics[METHOD]:
        main = k in PRIMARY
        sign = -1 if k in ("rrse", "raw_error") else 1
        obs = gain(
            {m: metrics[m][k] for m in METHODS}, METHOD, ELIGIBLE, sign, ADJUST if main else 1
        )
        if not main:
            obs.update(sim_lo="", sim_hi="", passes="")
        rivals[k] = obs["rival"]
        tests.append(dict(metric=k, primary=int(main), **obs))
    sides = [r["sides"][v] for r in seq for v in VERSIONS]
    profiles = {}
    for k in (*SEARCH, "selector"):
        rows = [arm(s, k)["write"] for s in sides]
        profiles[k] = dict(
            tails=dict(Counter(r["tail"] for r in rows)),
            soft=sum(r["soft"] for r in rows),
            profiles=dict(Counter(r["key"][1] for r in rows)),
            unused=sum(r["unused"] for r in rows),
        )
    audit = dict(
        sources=len(seq),
        groups=len(set(r["group"] for r in seq)),
        records=len(sides),
        cap=cap,
        total_bytes=len(sides) * cap,
        packets=len(sides) * len(ALL),
        positions=sum(r["teacher"]["n"] for r in sides),
        questions=2 * len(sides),
        raw_bytes=4 * sum(r["source_bytes"] for r in seq),
        seed=seed,
        draws=DRAWS,
        family=ADJUST,
        passed=sum(t["passes"] for t in tests if t["primary"]),
        selector=dict(Counter(s["selected"] for s in sides)),
        profiles=profiles,
        elapsed_s=sum(r["elapsed_s"] for r in seq),
        encoded_s=sum(r["encoded_s"] for r in sides),
        writer_peak=max(r["writer_peak"] for r in seq),
        teacher_peak_mlx=max(r["teacher_peak_mlx"] for r in seq),
        heads={k: disagreement(seq, rivals[k + "_verified"], k) for k in HEADS},
    )
    return dict(
        audit=audit,
        summary=summaries,
        comparisons=tests,
        costs=[cost(seq, k) for k in METHODS if k != "teacher"],
        sources=table,
    )


def collect(cap, dev=False, archived=False):
    from scope_run import lock

    pin = "development" if dev else lock(archived=archived)
    scope = "dev" if dev else "held"
    spec = json.loads(SPEC.read_text())[scope]
    rows = spec[:1] if dev else spec
    seq = []
    for i, source in enumerate(rows):
        path, folder = names(scope, i, cap)
        seq.append(checked(path, source, scope, i, cap, pin, None if archived else folder))
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=RATES)
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    seq = collect(args.cap, args.dev, args.archived)
    report = aggregate(seq, args.cap)
    stem = f"scope-{scope}-{args.cap}"
    for label, table in report.items():
        if label == "audit":
            save_json(ROOT / (stem + "-audit.json"), table)
        elif label != "comparisons" or not args.dev:
            save_csv(ROOT / (stem + "-" + label + ".csv"), table)
    print(
        "verified",
        stem,
        report["audit"]["packets"],
        report["audit"]["passed"] if not args.dev else "pilot",
        flush=True,
    )


if __name__ == "__main__":
    main()
