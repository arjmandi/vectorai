"""Grade all locator addresses, preserving best refuters and answer-type denominators."""

import csv
import sys
from collections import defaultdict

import numpy as np

from src.caraway import TEST, TRAIN, normalized, path, read, records
from src.caraway_features import addr, pages
from src.caraway_labels import Truth, ceilings, recalled, targets
from src.caraway_rank import located
from src.caraway_scope import Scope, restore
from src.caraway_stats import anonymize, rank_tables
from src.data import RESULTS
from src.guten import check
from src.velocity_store import check_seals

from .common import write


def locate(part):
    values = defaultdict(list)
    for r, t, p in zip(records("source"), records("rank"), records("scope"), strict=True):
        check(r["shard"] == t["shard"] == p["shard"])
        if r["split"] != (TEST if part == "eval" else TRAIN):
            continue
        choice = located(t)
        bits = restore(p)
        gold = read(path(r["shard"], "gold"), r["gold"])
        for j, ((s, k, familiar), g, raw) in enumerate(zip(pages(r), gold, bits, strict=True)):
            if (part == "eval" and k != "eval") or (part == "dev" and k not in ("fit", "val")):
                continue
            y = Truth.make(s, g, k)
            w, ids, cs, a, b = addr(s)
            check(len(w) == len(raw))
            left = Scope.make(raw, "cue")
            right = Scope.make(raw, "wide")
            good, inside = targets(y, cs, ids)
            pos = np.vstack((choice["positions"][j], choice["selected"][j]))
            hit = np.stack([recalled(pos, v) for v in (good, inside)], axis=1)
            facts = y.eligible()
            facts.update(ceilings(y, ids, left))
            expanded = ceilings(y, ids, right)
            facts.update(
                {u.replace("_cue_", "_wide_"): z for u, z in expanded.items() if "_cue_" in u}
            )
            facts.update(
                has_parent=int(inside.any()),
                has_long=int(good.any()),
                candidates=len(cs),
                words=len(w),
            )
            for z in ("text", "long", "both"):
                for d in (48, 112, 224):
                    check(
                        facts[f"{z}_raw_{d}"]
                        >= facts[f"{z}_cue_{d}"]
                        >= facts[f"{z}_wide_{d}"]
                        >= facts[f"{z}_sentence_{d}"]
                    )
            row = (normalized(s["title"]), hit, facts)
            values[k].append(row)
            if k == "eval":
                values["familiar" if familiar else "other"].append(row)
        print(r["shard"], sum(len(v) for v in values.values()), flush=True)
    order = ["fit", "val"] if part == "dev" else ["eval", "familiar", "other"]
    expected = {"fit": 2615, "val": 887, "eval": 7830, "familiar": 4177, "other": 3653}
    out = {}
    for subset in order:
        labels, hits, stats = zip(*values[subset], strict=True)
        check(len(hits) == expected[subset])
        total = np.array([[v[u] for u in ("n", "long", "text")] for v in stats])
        out[subset] = anonymize(labels, np.array(hits), total)
        tags = tuple(stats[0])
        out[subset + "_labels"] = np.array(tags)
        out[subset + "_sum"] = np.array([sum(v[u] for v in stats) for u in tags])
    return out


def export(part, action):
    check(part in ("dev", "eval") and action in ("export", "replay", "verify"))
    base = "caraway_" + part + "_locator"
    if action != "export":
        check_seals("CARAWAY-" + part.upper() + "-LOCATOR")
    check_seals("CARAWAY-LOCATE-PLAN", "CARAWAY-SCOPE-PLAN", "CARAWAY-LOCATE-CODE")
    f = RESULTS / (base + ".npz")
    if action != "replay":
        check_seals("CARAWAY-SOURCES", "CARAWAY-RANKINGS", "CARAWAY-SCOPES")
        if part == "eval":
            check_seals("CARAWAY-LOCK-PLAN", "CARAWAY-EVAL-PREDICTIONS")
        known = locate(part)
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        data = dict(z)
    if action != "replay":
        check(set(data) == set(known) and all(np.array_equal(known[k], v) for k, v in data.items()))
    summary = []
    scores = []
    paired = []
    for key, v in data.items():
        if "_" in key:
            continue
        y = dict(zip(data[key + "_labels"].tolist(), data[key + "_sum"].tolist(), strict=True))
        check(tuple(v[:, :3].sum(0)) == (y["n"], y["long"], y["text"]))
        summary.append(dict(part=key, clusters=len(v), **y))
        a, b = rank_tables(key, v)
        scores.extend(a)
        paired.extend(b)
    for suffix, rows in [("supply", summary), ("controls", scores), ("paired", paired)]:
        label = base + "_" + suffix
        if action == "export":
            write(label, rows)
        else:
            with (RESULTS / (label + ".csv")).open() as stream:
                for a, b in zip(rows, csv.DictReader(stream), strict=True):
                    check(set(a) == set(b))
                    for k, u in a.items():
                        if str(u) != b[k]:
                            check(abs(float(u) - float(b[k])) < 1e-8)
    print("verified", part, action, len(summary), len(scores), len(paired))


if __name__ == "__main__":
    export(*sys.argv[1:])
