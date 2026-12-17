"""Replay the frozen comparison using only summaries, group scores and queue corrections."""

import csv
import gc
import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.capacity_bench import assess
from src.conduit_bench import ALL, effects
from src.conduit_policy import JOINT, MAIN, PLANS, TERMS
from src.data import OUT, RESULTS
from src.rescue_grade import group_counts, stages
from src.squadshifts import COUNTS, HOME, MIX, PANELS, SECTIONS
from src.squadshifts_bench import (
    audit_minimum,
    count_table,
    fit,
    frontier,
    moves,
    problem,
    safety,
    summarize,
)
from src.squadshifts_grade import validate, weights
from src.squadshifts_rules import METHODS, layout
from src.velocity_store import check_seals

from .reader_replay import compare, load, records

PREFIX = "squadshifts_"
FILE = "squadshifts-mixtures.json"
DIAGNOSTIC = (
    "n",
    "hit",
    "present",
    "opening",
    "answer",
    "exhaustive",
    "at_source",
    "strongest_paid",
    "strongest_available",
)


def release(size, rounds, batches):
    out = defaultdict(list)
    for r in rounds:
        v = out[r["panel"], r["run"]]
        require(int(r["round"]) == len(v) + 1 and int(r["count"]) > 0, "Invalid release")
        v.append(int(r["count"]))
    info = {(r["panel"], r["run"]): r for r in batches}
    require(
        len(info) == len(batches)
        and set(out) == set(info) == {(k, z) for k in size for z in PLANS},
        "Missing releases",
    )
    for (p, key), r in info.items():
        z = out[p, key]
        _, budget = PLANS[key]
        require(
            int(r["n"]) == size[p]
            and int(r["budget"]) == budget
            and int(r["issued"]) == sum(z) == size[p] * budget // 16
            and int(r["first"]) == z[0]
            and int(r["rounds"]) == len(z)
            and int(r["largest"]) == max(z)
            and int(r["below32"]) == sum(c for c in z if c < 32),
            "Changed spend",
        )
    return out


def restored(record, out):
    file = out / ("squadshifts-fixed-" + record["panel"] + ".npz")
    require(
        digest(file) == record["sha"] and file.stat().st_size == int(record["bytes"]),
        "Changed fixed file",
    )
    with np.load(file) as h:
        v = dict(h)
    values = validate(v)
    c = v["counts"]
    require(
        len(c) == int(record["groups"])
        and c[:, 0].sum() == int(record["n"])
        and int(record["methods"]) == len(ALL)
        and len(v["values"]) == int(record["distinct"]),
        "Incomplete fixed table",
    )
    return c, v["table"], values


def reallocate(tag, sizes, counts, out, reps):
    with np.load(out / ("squadshifts-shifts-" + tag + ".npz")) as f:
        require(f.files == ["delta"], "Missing adjustments")
        delta = f["delta"]
    require(
        delta.shape == (len(JOINT), reps + 1, 5) and np.isfinite(delta).all(),
        "Invalid adjustment size",
    )
    w = weights(sizes, reps)
    valid = (w @ counts > 0).all(1)
    require(valid[0] and valid.sum() > 1, "No supported samples")
    if not valid.all():
        delta = delta[:, valid, :]
        w = w[valid]
    return delta, w.astype(np.float64)


def verify_diagnostics(tag, parts, records_, index):
    entries = list(group_counts(records_, tag, parts, ("group",), DIAGNOSTIC))
    lookup = {r["group"]: r for r in entries}
    a = lookup["all"]
    m = index[tag, MAIN]
    for r in entries:
        require(
            0 <= r["hit"] <= r["present"] <= r["n"]
            and r["at_source"] <= r["strongest_paid"] + 1e-10
            and max(r["opening"], r["exhaustive"], r["answer"], r["strongest_paid"])
            <= r["strongest_available"] + 1e-10,
            "Inconsistent maximum",
        )
        for field in ("hit", "present"):
            require(int(r[field]) == r[field], "Non-integer source count")
            r[field] = int(r[field])
    for g, h in [("present", "absent"), ("correct", "wrong")]:
        require(
            all(abs(a[k] - lookup[g][k] - lookup[h][k]) < 1e-8 for k in DIAGNOSTIC),
            "Unbalanced split",
        )
    require(
        a["n"] == m["n"]
        and abs(a["answer"] / a["n"] - m["f1"]) < 1e-10
        and abs(a["hit"] / a["n"] - m["source"]) < 1e-10
        and abs((a["answer"] - a["exhaustive"]) / a["n"] - m["f1_delta"]) < 1e-10
        and lookup["zero"]["n"] == m["buy0"]
        and lookup["low_retrieval"]["n"] == m["late_n"]
        and lookup["low_locator"]["n"] == m["hard_n"],
        "Inconsistent diagnostic",
    )
    return entries


def main(pilot=False, verify=False):
    layout()
    if not pilot:
        check_seals(
            "SQUADSHIFTS-PLAN",
            "SQUADSHIFTS-INPUTS",
            "SQUADSHIFTS-SERVICE",
            "SQUADSHIFTS-GRADES",
            "SQUADSHIFTS-ANALYSIS",
        )
        if verify:
            check_seals("SQUADSHIFTS-RESULTS")
    out = HOME / "design" if pilot else OUT
    where = out if pilot else RESULTS
    proof = out / FILE
    size = {"design": 432} if pilot else {p: COUNTS[p][0] for p in PANELS}
    sections = {"design": ("design",)} if pilot else SECTIONS
    prefix = "" if pilot else PREFIX
    reps = 100 if pilot else 10000
    ledger = load("squadshifts", where)
    tables = records(PREFIX + "dictionary", where)
    actions = count_table(records(prefix + "actions", where))
    counts = count_table(records(PREFIX + "counts", where))
    release(size, records(prefix + "rounds", where), records(prefix + "batches", where))
    require(
        tuple(ledger) == METHODS
        and {r["panel"]: int(r["n"]) for r in tables} == size
        and tuple(r["panel"] for r in tables) == tuple(size)
        and set(actions) == set(counts) == {(p, k) for k in METHODS for p in size}
        and all(set(r["panel"] for r in rows) == set(size) for rows in ledger.values()),
        "Incorrect study",
    )
    fixed = {r["panel"]: restored(r, out) for r in tables}
    group_sizes = {p: v[0] for p, v in fixed.items()}
    if not pilot:
        require(
            {r["panel"]: int(r["groups"]) for r in records(PREFIX + "inputs")}
            == {p: len(c) for p, c in group_sizes.items()},
            "Different number of clusters",
        )
    certificates = json.loads(proof.read_text()) if verify else {}
    output, minima = defaultdict(list), {}
    for tag, parts in sections.items():
        print("starting", tag, flush=True)
        local = {k: [r for r in ledger[k] if r["panel"] in parts] for k in METHODS}
        c = np.vstack([fixed[p][0] for p in parts])
        sizes = [len(fixed[p][0]) for p in parts]
        total = c.sum(0).tolist()
        task, ref = problem([fixed[p][1] for p in parts], total)
        if not verify:
            certificates[tag] = fit(tag, task)
        cost, bound, mix = audit_minimum(tag, task, certificates[tag])
        minima[tag] = cost
        individual = sum(size[p] * minima[p] for p in parts) / total[0]
        output["minimum"].append(dict(**bound, separate=float(individual)))
        output["shares"].extend(mix)
        output["reference"].append(
            dict(panel=tag, n=total[0], late_n=total[2], hard_n=total[3], groups=len(c), **ref)
        )
        scores = fixed[tag][2] if len(parts) == 1 else np.vstack([fixed[p][2] for p in parts])
        rows = list(summarize(tag, parts, local, actions, counts, group_sizes, ref, scores))
        idx = count_table(rows)
        output["summary"].extend(rows)
        delta, w = reallocate(tag, sizes, c, out, reps)
        curve, winners = frontier(tag, scores, c, w)
        output["frontier"].extend(winners)
        measured = assess(tag, local, JOINT, delta, curve, TERMS)
        for key, rs in measured.items():
            output[key].extend(rs)
        eligibility = list(
            safety(
                tag,
                measured["decision"],
                measured["envelope"],
                idx,
                cost,
                individual,
                reps,
                len(w) - 1,
            )
        )
        output["criteria"].extend(eligibility)
        output["effects"].extend(effects(tag, local, delta, w))
        output["transitions"].extend(moves(records(PREFIX + "moves", where), tag, parts, idx))
        output["stages"].extend(stages(records(PREFIX + "paths", where), tag, parts, idx))
        output["ceiling"].extend(
            verify_diagnostics(tag, parts, records(PREFIX + "diagnostic", where), idx)
        )
        print(
            "completed",
            tag,
            total[0],
            len(w) - 1,
            float(cost),
            rows[0]["f1"],
            eligibility[0]["passed"],
            flush=True,
        )
        del delta, w, curve, scores, local, task
        gc.collect()
    require(tuple(certificates) == tuple(sections), "Missing certificates")
    if not verify:
        proof.write_text(json.dumps(certificates, indent=2) + "\n")
        require(certificates == json.loads(proof.read_text()), "Lost certificate")
    if MIX in sections:
        primary = [r for r in output["criteria"] if r["method"] == MAIN]
        print("domains", [r["passed"] for r in primary[:-1]], "combined", primary[-1]["passed"])
    rows = 0
    for name, items in output.items():
        file = PREFIX + name
        if not verify:
            with (where / (file + ".csv")).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=items[0].keys())
                writer.writeheader()
                writer.writerows(items)
        rows += compare(records(file, where), items)
    print("verified", len(certificates), "mixtures,", rows, "rows", ",".join(output))


if __name__ == "__main__":
    require(
        sys.argv[1:] in ([], ["pilot"], ["pilot", "verify"], ["verify"]), "Usage: [pilot] [verify]"
    )
    main("pilot" in sys.argv[1:], "verify" in sys.argv[1:])
