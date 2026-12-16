"""Different questions about the cheapest plan and the best answer."""

import json
import sys

import numpy as np

from src.beacon import require
from src.beacon_bound import search, verify
from src.beacon_panel import build
from src.beacon_stats import column_totals
from src.crossing import DEPTH, MAIN, PANELS
from src.crossing_cost import breakdown, fixed, shifts
from src.data import CACHE, OUT
from src.velocity_store import check_seals

from .common import write
from .crossing_service import digest, observe, restore
from .reader_replay import compare, load, records

PUBLIC = OUT / "crossing-fixed.json"


def audit(groups):
    checks = {a["panel"]: a for a in records("crossing_summary") if a["method"] == MAIN}
    for p, r in checks.items():
        n = int(r["n"])
        for split in ("two", "five"):
            rows = [x for x in groups if x["split"] == split and x["panel"] == p]
            for col, what in (
                ("chosen_source", "source"),
                ("teacher_match", "equal"),
                ("reads", "reads"),
                ("tokens", "tokens"),
                ("adaptive_f1", "f1"),
            ):
                require(
                    abs(sum(float(x[col]) for x in rows) / n - float(r[what])) < 1e-10,
                    "Bad subtotal",
                )


def replay():
    groups = records("crossing_breakdown")
    audit(groups)
    n = compare(records("crossing_shift"), shifts(groups, PANELS))
    bank = load("crossing")
    dossiers = json.loads(PUBLIC.read_text())
    require(tuple(dossiers) == tuple(PANELS), "Panel order")
    for p in PANELS:
        row = dossiers[p]
        require(all(row[k] == v for k, v in fixed(bank, p).items()), "Changed lower bound")
        result, weights = verify(row)
        print(p, result, weights, flush=True)
    print(n, "components checked")


def main():
    check_seals("CROSSING-GRADE", "CROSSING-SERVICE", "CROSSING-COST-CODE", "CROSSING-COST-PLAN")
    bank = load("crossing")
    audits = {k["panel"]: k for k in records("crossing_audit")}
    proofs = {}
    groups = []
    for r in records("crossing_service"):
        p = r["panel"]
        actions = restore(p, r, records("crossing_actions"))
        y, raw, _, _ = observe(p)
        dest = CACHE / "checks" / f"{p}-target.npz"
        require(digest(dest) == audits[p]["target_sha"], "Changed answers")
        with np.load(dest, allow_pickle=False) as t:
            d = t["grade"][:, :, [0, 4], 1].astype(float)
            source = t["source"]
            ledger = build(y, raw, d, source, t["cluster"])
        groups.extend(breakdown(p, ledger, source, actions[MAIN]))
        task = fixed(bank, p)
        for k, entry in zip(DEPTH, task["entries"], strict=True):
            require(column_totals(ledger, actions[k].mask) == entry, "Precision changed")
        proofs[p] = search(**task)
        del ledger
    audit(groups)
    PUBLIC.write_text(json.dumps(proofs, indent=2) + "\n")
    write("crossing_breakdown", groups)
    write("crossing_shift", shifts(groups, PANELS))
    replay()


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        replay()
    elif len(sys.argv) == 1:
        main()
    else:
        raise ValueError("Provide no argument or replay")
