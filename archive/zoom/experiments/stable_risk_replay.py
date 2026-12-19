"""Independent schedule, disagreement and time checks on anonymous four-request records."""

import math
import sys
from collections import Counter

import numpy as np

from src.portrait import ensure
from src.stable_risk import KEYS, counts, schedule
from src.velocity_store import check_seals

from .common import write
from .reader_replay import compare, records

METHODS = ("fresh", "existing", "uniform", "online")
ROLES = ("original", "progress", "brief")
MEASURED = ("seconds", "planner", "first")
TOTALS = (
    *KEYS,
    "positions",
    "tokens",
    "blocks",
    "changed_layers",
    "elements",
    "vocab",
    "generated",
)


def parse(r):
    return {
        k: v if k in ("method", "role") else float(v) if k in MEASURED else int(v)
        for k, v in r.items()
    }


def recalc(rows, inventory, totals):
    index = {int(x["session"]): x["role"] for x in inventory}
    ensure(len(inventory) == len(index) and sorted(index) == list(range(len(index))))
    d = {(x["session"], x["level"], x["method"]): x for x in rows}
    ensure(len(rows) == len(d) == len(index) * 16)
    for t, role in index.items():
        ensure(role in ROLES)
        sizes = [(d[t, j, "existing"]["positions"], d[t, j, "existing"]["keep"]) for j in range(4)]
        shape = schedule(sizes)
        ensure(sum(a["risk"] for a in shape) == 1)
        slots = [d[t, 0, m]["slot"] for m in METHODS]
        ensure(sorted(slots) == list(range(4)))
        prior = 0
        for j, ((n, k), p) in enumerate(zip(sizes, shape, strict=True)):
            first = d[t, j, "fresh"]
            u = 512 * (min(k, max(prior - 1, 0)) // 512)
            lengths = (n, n - k, n - u, p["paid"])
            for h, m in enumerate(METHODS):
                x = d[t, j, m]
                ensure(
                    (x["role"], x["slot"]) == (role, slots[h])
                    and all(x[s] == v for s, v in p.items())
                )
                ensure(x["positions"] == n and x["tokens"] == lengths[h])
                ensure(x["blocks"] == (p["calls"] if h == 3 else (lengths[h] + 511) // 512))
                ensure(x["elements"] == 36 * 2 * 1024 * n and x["vocab"] == 151936)
                ensure(all(math.isfinite(x[z]) for z in MEASURED))
                ensure(x["planner"] >= 0 and 0 < x["first"] <= x["seconds"])
                ensure(
                    0 <= x["key"] <= x["elements"] // 2 and 0 <= x["value"] <= x["elements"] // 2
                )
                ensure(0 <= x["logits"] <= x["vocab"] and 0 <= x["changed_layers"] <= 36)
                ensure(
                    0 < x["generated"] <= 80
                    and (x["changed"] or first["generated"] == x["generated"])
                )
                ensure(
                    x["words"] in (0, 1) and x["changed"] in (0, 1) and x["words"] <= x["changed"]
                )
                ensure(x["discrepancy"] == int(any(x[k] for k in KEYS[:-1])))
                ensure(m != "fresh" or not x["discrepancy"])
            prior = n
    full = {(x["role"], x["method"]): x for x in totals}
    ensure(len(full) == len(totals) == 4 * (len(set(index.values())) + 1))
    for (role, m), x in full.items():
        part = [y for y in rows if y["method"] == m and (role == "all" or y["role"] == role)]
        ensure(len(part) == int(x["n"]) > 0)
        ensure(all(int(x[k]) == sum(y[k] for y in part) for k in TOTALS))
        for mode in ("first", "seconds"):
            ensure(abs(float(x[mode]) - sum(y[mode] + y["planner"] for y in part)) < 1e-8)
    return index


def draws(rows, index, n=20000):
    a = np.zeros((len(index), len(METHODS), 2))
    for x in rows:
        a[x["session"], METHODS.index(x["method"])] += (
            np.array([x["first"], x["seconds"]]) + x["planner"]
        )
    rng = np.random.default_rng(325627)
    sample = np.zeros((n, len(METHODS), 2))
    for role in ROLES:
        idx = sorted(i for i, v in index.items() if v == role)
        if idx:
            sample += a[rng.choice(idx, size=(n, len(idx)))].sum(1)
    all_cost = a.sum(0)
    for j, k in enumerate(("first", "seconds")):
        for i, m in enumerate(METHODS[:-1]):
            value = all_cost[i, j] / all_cost[-1, j]
            lo, hi = np.percentile(sample[:, i, j] / sample[:, -1, j], [2.5, 97.5])
            wins = int(np.sum(a[:, -1, j] < a[:, i, j]))
            yield dict(
                metric=k,
                baseline=m,
                online_wins=wins,
                sessions=len(a),
                observed=value,
                lower=lo,
                upper=hi,
                draws=n,
            )


def run(export):
    check_seals("STABLE-RISK", "STABLE-RISK-CODE", "STABLE-RISK-REPLAY-CODE")
    rows = [parse(v) for v in records("stable_risk_timing")]
    index = recalc(rows, records("stable_risk_sessions"), records("stable_risk_summary"))
    ensure(Counter(index.values()) == {role: 13 for role in ROLES})
    c = compare(records("stable_risk_counts"), list(counts(rows)))
    results = list(draws(rows, index))
    tag = "stable_risk_pairs"
    if export:
        write(tag, results)
    print("verified", len(rows), c, compare(records(tag), results))


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["export"]))
    run(bool(sys.argv[1:]))
