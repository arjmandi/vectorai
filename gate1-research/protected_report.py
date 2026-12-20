"""Descriptive within-schedule comparison. Complete development receipts only."""

import argparse
import json
from itertools import product

import numpy as np
from counter_data import MANIFEST
from counter_reader import DIRECT, METHODS
from protected_wire import ARMS
from qa_report import DRAWS, draws, gain
from surface_fit import ROOT
from zone_screen import CAPS, GLOBAL

from common import digest, save_csv, save_json, verify

SEED = 272923
BASIC = list(DIRECT)
MODES = ["_".join(a) for a in ARMS]
RIVALS = BASIC + [k for k in MODES if not k.startswith("field_") and not k.endswith("_free")]
METRICS = ("correct", "edits")
COMPARISONS = {
    "best": RIVALS,
    "free": ["field_free"],
    "last": ["field_last"],
    "hold": ["field_hold"],
}
FAMILY = len(CAPS) * len(GLOBAL) * len(METRICS) * len(COMPARISONS)


def collect(pilot):
    name = "pilot" if pilot else "dev"
    path = ROOT / f"protected-{name}"
    files = json.loads((ROOT / f"protected-{name}-check.json").read_text())
    for k, v in files["program"].items():
        verify(ROOT / k, v)
    source = ROOT / f"zone-{name}-plans.json"
    cases = json.loads(source.read_text())["cases"]
    meta = json.loads(MANIFEST.read_text())["dev"]["rows"]
    n = 1 if pilot else len(meta)
    if n != files["pairs"] or len(files["files"]) != 4 * n:
        raise ValueError("Missing version")
    records = {}
    keys = product(range(n), CAPS, ("before", "after"))
    for ref, file, key in zip(cases, files["files"], keys, strict=True):
        i, cap, side = key
        if file["path"] != f"{i:02}-{cap}-{side}.json":
            raise ValueError("Incorrect file")
        row = json.loads(verify(path / file["path"], file["sha256"]).read_text())
        if row["reference"] != digest(source):
            raise ValueError("Wrong baseline")
        for f, v in zip(("i", "cap", "side"), key, strict=True):
            if row[f] != v or ref[f] != v:
                raise ValueError("Mismatched transaction")
        if row["uid"] != ref["uid"] or row["n"] != ref["n"] or row["n"] != meta[i]["n"]:
            raise ValueError("Wrong input")
        for j, r in zip(GLOBAL, row["plans"], strict=True):
            check = ref["plans"][j]
            if j != r["j"] or r["rate"] != check["rate"] or r["sha256"] != check["sha256"]:
                raise ValueError("Plan mismatch")
            rate = r["rate"]
            if (
                8 * (rate["header"] + rate["regions"] + rate["padding"])
                + rate["signs"]
                + rate["rounding"]
                != cap * 8
            ):
                raise ValueError("Wrong rate")
            scores = verify_plan(r, check, row["n"], meta[i]["positions"])
            records[i, cap, side, j] = dict(n=row["n"], peak=row["peak"], plan=r, scores=scores)
    return name, meta[:n], records


def verify_plan(r, ref, n, positions):
    if not 0 <= len(r["bad"]) <= r["count"] <= n or len({t["pos"] for t in r["bad"]}) != len(
        r["bad"]
    ):
        raise ValueError("Wrong fixed set")
    if len({a["sha256"] for a in r["arms"]}) != len(ARMS):
        raise ValueError("Changed number of physical reads")
    if [q["position"] for q in ref["sites"]] != positions:
        raise ValueError("Wrong site")
    known = {
        k: dict(correct=ref["all_correct"][k], sites=[int(k in t["hits"]) for t in ref["sites"]])
        for k in METHODS
    }
    if known["prior"]["correct"] != r["local_correct"]:
        raise ValueError("Local rule mismatch")
    for (rule, operation), z in zip(ARMS, r["arms"], strict=True):
        if (rule, operation) != (z["rule"], z["operation"]):
            raise ValueError("Changed order")
        if operation == "free" and any(z[k] != v for k, v in known[rule].items()):
            raise ValueError("Changed original")
        if operation != "free" and (
            z["reversals"] or z["protected_correct"] != r["count"] - len(r["bad"])
        ):
            raise ValueError("Reversal")
        if not (
            0 <= z["protected_correct"] <= r["count"] and 0 <= z["other_correct"] <= n - r["count"]
        ):
            raise ValueError("Inconsistent counts")
        if z["correct"] != z["other_correct"] + z["protected_correct"]:
            raise ValueError("Counts differ")
        if len(z["sites"]) != len(positions) or not set(z["sites"]).issubset({0, 1}):
            raise ValueError("Wrong site flags")
        if operation in ("hold", "protect") and not 0 <= z["excess"] <= 1.0e-6:
            raise ValueError("Excess")
        initial = known[rule]["correct"]
        if initial + sum(z[v]["gained"] - z[v]["lost"] for v in ("other", "fixed")) != z["correct"]:
            raise ValueError("Invalid transition")
        changes = z["changes"]
        if len({e["pos"] for e in changes}) != len(changes) or any(
            t["edited"] != (t["pos"] in positions) or not 0 <= t["pos"] < n for t in changes
        ):
            raise ValueError("Invalid change sites")
        for key, b in (("fixed", True), ("other", False)):
            if z[key]["changed"] != sum(e["fixed"] == b for e in changes):
                raise ValueError("Wrong change count")
        if operation == "last" and z["other"]["changed"]:
            raise ValueError("Terminal leak")
        if rule in ("single", "frozen") and z["other"]["changed"]:
            raise ValueError("One-step leak")
        known[f"{rule}_{operation}"] = z
    return known


def paired(sides, positions, arm):
    left, right = [r["scores"][arm] for r in sides]
    both = np.asarray(left["sites"]) * np.asarray(right["sites"])
    if len(both) != len(positions):
        raise ValueError("Missing partner")
    return dict(
        correct=left["correct"] + right["correct"],
        edits=int(both.sum()),
        n=sum(x["n"] for x in sides),
        sites=len(positions),
    )


def compare(data, meta, cap, j, *, pilot):
    groups = [row["group"] for row in meta]
    if len(set(groups)) != len(groups):
        raise ValueError("Not independent collections")
    if len({k for row in meta for k in row["groups"]}) != sum(
        len(set(row["groups"])) for row in meta
    ):
        raise ValueError("Overlapping collections")
    w = draws(groups, SEED)
    parts = [[data[i, cap, side, j] for side in ("before", "after")] for i in range(len(meta))]
    allrows = [d for pair in parts for d in pair]
    rates = [r["plan"]["rate"] for r in allrows]
    counts = dict(
        cap=cap,
        j=j,
        pairs=len(meta),
        n=sum(r["n"] for r in allrows),
        positions=sum(len(x["positions"]) for x in meta),
        fixed=sum(r["plan"]["count"] for r in allrows),
        mistaken=sum(len(r["plan"]["bad"]) for r in allrows),
        header=sum(p["header"] for p in rates),
        regions=sum(p["regions"] for p in rates),
        signs=sum(p["signs"] for p in rates),
        rounding=sum(p["rounding"] for p in rates),
        padding=sum(p["padding"] for p in rates),
        write_s=sum(r["plan"]["write_s"] for r in allrows),
        peak=max(r["peak"] for r in allrows),
    )
    scores = {key: {} for key in METRICS}
    totals = []
    for arm in [*BASIC, *MODES]:
        values = [
            paired(pair, row["positions"], arm) for pair, row in zip(parts, meta, strict=True)
        ]

        def pool(key, values=values):
            return w @ np.asarray([t[key] for t in values])

        for k, div in (("correct", "n"), ("edits", "sites")):
            scores[k][arm] = 100.0 * pool(k) / pool(div)
        col = {k: int(pool(k)[0]) for k in METRICS}
        stats = dict(
            fixed_correct="",
            other_correct="",
            reversals="",
            excess="",
            calls="",
            seconds="",
            tag_s="",
        )
        for key in ("fixed", "other"):
            for action in ("changed", "gained", "lost"):
                stats[key + "_" + action] = ""
        if arm in MODES:
            u = [r["scores"][arm] for r in allrows]
            stats.update(
                fixed_correct=sum(x["protected_correct"] for x in u),
                other_correct=sum(x["other_correct"] for x in u),
                reversals=sum(x["reversals"] for x in u),
                excess=max(x["excess"] or 0.0 for x in u),
                calls=sum(x["calls"] for x in u),
                seconds=sum(x["seconds"] for x in u),
                tag_s=sum(x["tag_s"] for x in u),
            )
            for key in ("fixed", "other"):
                for action in ("changed", "gained", "lost"):
                    stats[key + "_" + action] = sum(x[key][action] for x in u)
        totals.append(dict(**counts, arm=arm, **col, **stats))
    limits = []
    if not pilot:
        for metric, table in scores.items():
            for task, rivals in COMPARISONS.items():
                entry = gain(table, "field_protect", rivals, adjust=FAMILY)
                limits.append(dict(cap=cap, j=j, metric=metric, contrast=task, **entry))
    return totals, limits


def main(pilot):
    name, meta, data = collect(pilot)
    rows = []
    limits = []
    for cap, j in product(CAPS, GLOBAL):
        results, contrasts = compare(data, meta, cap, j, pilot=pilot)
        rows.extend(results)
        limits.extend(contrasts)
    if not pilot and len(limits) != FAMILY:
        raise ValueError("Incorrect comparison family")
    stem = "protected-" + name
    save_csv(ROOT / (stem + "-summary.csv"), rows)
    if limits:
        save_csv(ROOT / (stem + "-contrasts.csv"), limits)
    audit = dict(
        pairs=len(meta),
        plans=len(data),
        records=len(data) * len(ARMS),
        grouped_draws=0 if pilot else DRAWS,
        seed=SEED,
        limits=len(limits),
        peak=max(x["peak"] for x in rows),
        max_excess=max(r["excess"] or 0.0 for r in rows),
        pilot=pilot,
        check=digest(ROOT / (stem + "-check.json")),
    )
    save_json(ROOT / (stem + "-audit.json"), audit)
    print("verified", name, audit["records"], len(limits), audit["max_excess"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
