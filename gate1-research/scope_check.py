"""Verify every quartet, candidate search and rate calculation before reporting."""

import math

import numpy as np
from angular_wire import BATCHES, SCHEDULE
from cavity_wire import MODES, flat
from counter_check import packet as static_packet
from counter_check import require
from modifier_wire import header
from qa_metrics import WIDTHS
from scope_bind import prompt
from scope_fit import ALL, DIRECT, MENU, SEARCH, criterion
from scope_sources import LENGTH, VERSIONS, text_key
from turn_planes import LEVELS
from turn_trial import bytecheck

from common import verify


def match_arm(key):
    policy, _, name = key
    if policy:
        return 32 if name == "field" else 1 if name == "frozen" else MODES[name]
    return {
        "once": 0,
        "row": 0,
        "fast": 6,
        "direct": 12,
        "damped": 24,
        "exact": 24,
        "prior": 0,
        "nominal": 0,
        "position": 1,
        "single": 1,
        "frozen": 1,
        "stack": 4,
        "deep": 8,
        "tied": 16,
        "field": 16,
    }[name]


def search(arm, c, center, cap, buf):
    options = SEARCH[arm]
    rows = c["trace"]
    require(len(rows) == len(MENU) * len(options) * 2, "Candidate missing")
    floor = min(x[1] for x in rows)
    for s, k, j in rows:
        require(0 <= k <= j <= LENGTH, "Invalid class count")
        require(
            (s is None and k > floor) or (s is not None and math.isfinite(s) and s >= 0),
            "Invalid candidate loss",
        )
    results = {j: criterion(*r, center, LENGTH) for j, r in enumerate(rows) if r[0] is not None}
    require(
        c["lifts"] >= 1
        and c["identical"] >= 0
        and c["skipped"] == len(rows) - len(results)
        and c["lifts"] + c["identical"] == len(results),
        "Contextual lift count",
    )
    j = min(results, key=results.__getitem__)
    require(j == c["index"] and tuple(c["loss"]) == results[j], "Selection objective changed")
    require(rows[j] == [c["sse"], c["classes"], c["errors"]], "Winner details changed")
    a, b = divmod(j // 2, len(options))
    require(
        tuple(c["key"]) == options[b] and c["tail"] == MENU[a] and int(c["soft"]) == j % 2,
        "Candidate indexing",
    )
    require(c["calls"] == match_arm(options[b]) and 0 <= c["unused"] <= c["tail"], "Work or signs")
    require(c["sum_error"] <= 1.0e-5 and c["minimum"] >= -1.0e-6, "Invalid numerical state")
    if buf is not None:
        key, base = flat(buf)
        f, _, n, style = header(base)
        batch, z = divmod(f[8], len(SCHEDULE))
        require(
            (key, f[5], f[6], n, style, f[11] % 2)
            == (options[b], LENGTH, cap, c["tail"], "frequency", j % 2),
            "Wire identity",
        )
        require(
            LEVELS[f[3]] == 1
            and BATCHES[batch] == 128
            and SCHEDULE[z] == (12, 24.0, "active", 384),
            "Acquisition profile",
        )
        require((f[9], f[10]) == (c["rate"]["regions"], c["rate"]["signs"]), "Component count")


def scores(row, source, v):
    require(row["n"] == LENGTH and 0 <= row["correct"] <= LENGTH, "Wrong length")
    require((row["failure"] is None) == (row["correct"] == LENGTH), "Missing error")
    require(row["relation"] == row["subject"] * row["aux"] * row["adv"], "Relation count")
    require(row["support"] == row["relation"] * row["next"], "Support count")
    require(row["sse"] >= 0 and np.isfinite(row["sse"]), "State error")
    require(len(row["lexical_digest"]) == 64, "Missing reconstructed lexical fingerprint")
    for label in ("binding", "neural"):
        records = row[label]
        require(len(records) == 2, "Missing question")
        for j, r in enumerate(records):
            k = j ^ (VERSIONS.index(v) >> 1)
            q = prompt(source["auxiliary"], ("not", source["positive"])[j])
            require((r["qid"], r["site"]) == (text_key(q), k), "Prompt or changed site")
            require(r["expected"] == source["spans"]["subject"][k], "Location changed")
            a, b = r["range"]
            require(
                (0 <= a < b <= LENGTH) or (label == "binding" and (a, b) == (-1, -1)),
                "Response position",
            )
            require(r["located"] == int(r["range"] == r["expected"]), "Location bit")
            require(
                r["verified"] == r["exact"] * r["located"] * r["retained"], "Verification changed"
            )
            x, y, z = r["levels"]
            require(1 >= r["verified"] >= x >= y >= z >= 0, "Non-nested views")
        require(row["support"] == records[0]["retained"] * records[1]["retained"], "Both supports")
        total = sum(r["verified"] for r in records)
        require(
            total == row[label + "_verified"] and int(total == 2) == row[label + "_both"],
            "Answer totals",
        )
        for j, w in enumerate(WIDTHS):
            require(row[f"{label}_{w}"] == sum(r["levels"][j] for r in records), "View totals")


def validate(row, source, scope, i, cap, pin, folder):
    require(
        (row["scope"], row["i"], row["group"], row["cap"], row["lock"])
        == (scope, i, source["group"], cap, pin),
        "Scope or lock changed",
    )
    require(
        row["source_bytes"] == source["size"] and set(row["sides"]) == set(VERSIONS),
        "Incomplete quartet",
    )
    for v in VERSIONS:
        side = row["sides"][v]
        require(
            side["uid"] == source["uids"][v] and 0 < side["center"] <= side["energy"],
            "Source or state denominator",
        )
        scores(side["teacher"], source, v)
        require(side["teacher"]["sse"] == 0, "Teacher changed")
        rec = side["outcomes"]
        require(set(rec) == set(ALL), "Missing comparison")
        for name, c in rec.items():
            w = c["write"]
            bytecheck(w, cap)
            require(
                len(c["sha256"]) == 64 and np.isfinite(w["write_s"]) and w["write_s"] > 0,
                "Invalid cost or missing packet",
            )
            require(
                c["sse"] >= 0 and math.isclose(w["sse"], c["sse"], rel_tol=1.0e-5, abs_tol=1.0e-7),
                "Writer/reader discrepancy",
            )
            buf = None
            if folder is not None:
                buf = verify(folder / v / name, c["sha256"]).read_bytes()
                require(len(buf) == cap, "Rate violation")
            if name in SEARCH:
                search(name, w, side["center"], cap, buf)
                require(
                    c["calls"] == w["calls"] and c["unused"] == w["unused"], "Replay work differs"
                )
            elif buf is not None:
                static_packet(buf, name, w, LENGTH, cap)
            scores(c, source, v)
        require(
            side["selected"] == min(DIRECT, key=lambda name: rec[name]["write"]["loss"]),
            "Direct policy changed",
        )
