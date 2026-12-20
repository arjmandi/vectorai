"""Audit allocation and nominal sign gaps using the published date angle tables."""

import argparse
import csv
import json
from collections import Counter

import numpy as np
from qa_report import DRAWS, draws, gain
from surface_fit import ROOT

from common import digest, save_csv, save_json, verify

ARMS = ("field", "prior")
MEASURES = (
    "edited_signs",
    "unique_match",
    "targets_unique",
    "field_edited",
    "prior_edited",
    "field_targets",
    "prior_targets",
    "field_words",
    "prior_words",
)


def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def kind(x):
    if not int(x["available"]):
        return "absent"
    if not int(x["compatible"]):
        return "contradicted"
    if int(x["alternatives"]) == 1:
        return "unique"
    return "ambiguous" if int(x["signs"]) else "unmeasured"


def summarize(left, right):
    out = Counter()
    common = (
        "i",
        "site",
        "target",
        "side",
        "required",
        "writer",
        "profile",
        "shift",
        "soft",
        "signs",
        "alternatives",
        "available",
        "compatible",
    )
    for x, y in zip(left, right, strict=True):
        if any(x[k] != y[k] for k in common):
            raise ValueError("Mismatched reader plans")
        a = int(x["correct"])
        b = int(y["correct"])
        if a * b == 1 and x["read"] != y["read"]:
            raise ValueError("Mismatched truth")
        out["n"] += 1
        out["field"] += a
        out["prior"] += b
        out["both"] += a * b
    return out


def buckets(rows, plan):
    cells = {}
    for x in rows:
        if x["writer"] != plan:
            continue
        key = (int(x["i"]), int(x["site"]), x["side"], x["reader"])
        if key in cells:
            raise ValueError("Duplicate site")
        cells[key] = x
    order = sorted(set(k[:3] for k in cells))
    if len(cells) != len(order) * 2:
        raise ValueError("Invalid arm count")
    return [[cells[k + (a,)] for k in order] for a in ARMS]


def totals(rows, sums, plan):
    left, right = buckets(rows, plan)
    summarize(left, right)
    table = {}
    for k in sorted(set(map(kind, left))):
        table[k] = dict(
            summarize([x for x in left if kind(x) == k], [x for x in right if kind(x) == k])
        )
    groups = sorted(set(int(x["i"]) for x in left))
    by_source = []
    for i in groups:
        r = [x for x in left if int(x["i"]) == i]
        length = sum(int(x["target"]) for x in r)
        sample = dict(
            i=i,
            plan=plan,
            total=len(r),
            target=length,
            edited_signs=sum(int(x["signs"]) for x in r),
            unique_match=sum(kind(x) == "unique" for x in r),
            targets_unique=sum(kind(x) == "unique" and int(x["target"]) for x in r),
        )
        for mode, seq in zip(ARMS, (left, right), strict=True):
            pair = [x for x in seq if int(x["i"]) == i]
            sites = sorted(set(int(x["site"]) for x in pair))
            score = Counter()
            for j in sites:
                a, b = [x for x in pair if int(x["site"]) == j]
                if a["target"] != b["target"] or {a["side"], b["side"]} != {"before", "after"}:
                    raise ValueError("Unpaired year")
                correct = int(a["correct"]) * int(b["correct"])
                score["edits"] += correct
                score["targets"] += correct * int(a["target"])
            readings = [
                x for x in sums if x["reader"] == mode and x["writer"] == plan and int(x["i"]) == i
            ]
            if (
                len(readings) != 2
                or sum(int(x["edit_signs"]) for x in readings) != sample["edited_signs"]
            ):
                raise ValueError("Sign budget mismatch")
            sample[mode + "_edited"] = score["edits"]
            sample[mode + "_targets"] = score["targets"]
            sample[mode + "_words"] = sum(int(x["right"]) for x in readings)
            sample["positions"] = sum(int(x["positions"]) for x in readings)
        by_source.append(sample)
    return table, by_source


def estimates(w, sample):
    def col(k):
        return w @ np.asarray([x[k] for x in sample], dtype=float)

    out = {}
    for metric in MEASURES:
        if metric == "edited_signs":
            out[metric] = col(metric) / col("total")
        elif metric.endswith("_words"):
            out[metric] = 100 * col(metric) / col("positions")
        else:
            den = "target" if "target" in metric else "total"
            scale = 100 if "unique" in metric else 200
            out[metric] = scale * col(metric) / col(den)
    return out


def run(cap):
    stem = f"counter-held-{cap}"
    info = ROOT / f"{stem}-angle-summary.json"
    angles = json.loads(info.read_text())
    verify(ROOT / f"{stem}-audit.json", angles["source"])
    sites = ROOT / f"{stem}-angles.csv"
    readers = ROOT / f"{stem}-angle-rows.csv"
    rows, sums = load_csv(sites), load_csv(readers)
    if len(rows) != 238 * 8 or len(sums) != 68 * 4:
        raise ValueError("Incomplete panel")
    seed = 754510 + cap
    w = draws(np.arange(34), seed)
    summary = {}
    sample = {}
    stats = {}
    for plan in ARMS:
        summary[plan], sample[plan] = totals(rows, sums, plan)
        if [x["i"] for x in sample[plan]] != list(range(34)):
            raise ValueError("Missing source")
        stats[plan] = estimates(w, sample[plan])
        for r in angles["summary"]:
            if r["writer"] != plan:
                continue
            for key, actual in (
                ("edited", "correct"),
                ("targets", "target_correct"),
                ("words", "correct_positions"),
            ):
                if sum(t[r["reader"] + "_" + key] for t in sample[plan]) != r[actual]:
                    raise ValueError("Incorrect reconstruction total")
    family = 2 * len(MEASURES)
    result = []
    for k in MEASURES:
        z = {name: stats[name][k] for name in ARMS}
        result.append(dict(metric=k, **gain(z, "prior", ["field"], adjust=family)))
    save_csv(ROOT / f"{stem}-angle-effects.csv", result)
    save_json(
        ROOT / f"{stem}-angle-groups.json",
        dict(
            summary=summary,
            draws=DRAWS,
            seed=seed,
            family=family,
            by_source=sample,
            sha256={p.name: digest(p) for p in (info, sites, readers)},
        ),
    )
    print("verified", len(rows), len(sums), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(768, 896))
    run(parser.parse_args().cap)
