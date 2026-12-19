"""Replay certificates, uncertainty and paired attribution entirely from public aggregates."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.capacity import MAIN as ORIGINAL
from src.capacity_bench import assess, verify
from src.conduit_bench import ALL, check_pair, combine, effects, extend, improve, prices
from src.conduit_policy import CURRENT, FREE, JOINT, MAIN, OLD, PLANS, TERMS
from src.data import OUT
from src.quotation_benchmark import Comparison
from src.rescue_grade import stages
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS

from .capacity_report import PROOF as PREVIOUS
from .capacity_report import prepare
from .common import write
from .dividend_report import price_calls
from .reader_replay import compare, load, records

PROOF = OUT / "conduit-fixed.json"


def audit():
    rounds = defaultdict(list)
    for r in records("conduit_rounds"):
        v = rounds[r["panel"], r["run"]]
        require(int(r["round"]) == len(v) + 1 and int(r["count"]) > 0, "Invalid synchronization")
        v.append(int(r["count"]))
    info = {(r["panel"], r["run"]): r for r in records("conduit_batches")}
    require(set(rounds) == set(info) == {(k, z) for k in PANELS for z in PLANS}, "Missing releases")
    for (p, name), r in info.items():
        n = PANELS[p]
        _, budget = PLANS[name]
        count = rounds[p, name]
        require(
            int(r["n"]) == n
            and int(r["budget"]) == budget
            and int(r["issued"]) == sum(count) == n * budget // 16
            and int(r["first"]) == count[0]
            and int(r["rounds"]) == len(count)
            and int(r["largest"]) == max(count)
            and int(r["below32"]) == sum(v for v in count if v < 32),
            "Changed queue spending",
        )


def readers():
    ledger = load("conduit")
    require(tuple(ledger) == CURRENT and CURRENT[0] == MAIN, "Unexpected methods")
    actions = records("conduit_actions")
    summary = list(
        Comparison(CURRENT, (), (), ()).totals(ledger, actions, records("conduit_counts"))
    )
    require(
        all(v["buy0"] == v["n"] and v["reordered"] == 0 for v in summary if v["method"] == FREE),
        "Nonzero fixed depth",
    )
    price_calls(summary, actions)
    prices(actions, summary)
    index = {(v["panel"], v["method"]): v for v in summary}
    for r in records("capacity_summary"):
        if r["method"] == OLD:
            index[r["panel"], OLD] = dict(r, n=int(r["n"]), buy0=int(r["buy0"]))
    ledger[OLD] = load("capacity")[OLD]
    return ledger, summary, index


def fixed():
    old = json.loads(PREVIOUS.read_bytes())
    exact = records("conduit_exact")
    free = load("conduit")[FREE]
    for i, (panel, parts, _, _, prior, front, _) in enumerate(prepare()):
        cost = [r for r in free if r["panel"] in parts]
        task = extend(prior, cost, exact)
        inputs, stats = improve(front, cost, panel.controls["retrieval_8"])
        yield panel, parts, prior, old[i], task, inputs, stats


def report(export):
    check_seals(
        "CONDUIT-PLAN",
        "CONDUIT-CODE",
        "CONDUIT-SERVICE",
        "CONDUIT-AUDIT",
        "CONDUIT-GRADE-CODE",
        "CONDUIT-GRADES",
        "CONDUIT-ANALYSIS",
        "CAPACITY-GRADES",
        "CAPACITY-ANALYSIS",
        "CAPACITY-REPORT",
        "ACCORD-GRADES",
        "ACCORD-ANALYSIS",
        "ACCORD-REPORT",
        "DIVIDEND-GRADES",
        "DIVIDEND-REPORT",
        "RESCUE-GRADE",
        "SCOUT-GRADE",
        "YARDSTICK-GRADE",
        "OVERTAKE-GRADE",
        "TILT-GRADE",
    )
    audit()
    ledger, summary, index = readers()
    table = defaultdict(list)
    table["summary"] = summary
    paths, moves = records("conduit_paths"), records("conduit_moves")
    proofs = [] if export else json.loads(PROOF.read_bytes())
    with np.load(OUT / "conduit-shifts.npz") as f, np.load(OUT / "capacity-shifts.npz") as g:
        require(tuple(f) == tuple(g) == tuple(COLLECTIONS), "Missing reallocation draws")
        for i, (panel, parts, previous, old, task, inputs, stats) in enumerate(fixed()):
            tag = panel.name
            if export:
                proofs.append(panel.solve(task))
            bound, share = verify(panel, previous, old, task, proofs[i], ALL)
            table["limits"].append(bound)
            table["shares"].extend(share)
            table["free"].append(dict(panel=tag, **stats))
            local = {k: [r for r in ledger[k] if r["panel"] in parts] for k in JOINT}
            for data in local.values():
                check_pair(data, panel.controls["retrieval_8"])
            delta = np.concatenate((f[tag], g[tag][ORIGINAL.index(OLD)][None]))
            result = assess(tag, local, JOINT, delta, inputs, TERMS)
            for k, v in result.items():
                table[k].extend(v)
            table["effects"].extend(effects(tag, local, delta, inputs[0]))
            table["transitions"].extend(combine(moves, tag, index))
            table["stages"].extend(stages(paths, tag, parts, index))
            print(
                tag,
                bound["reads"],
                result["decision"][0]["pass_all"],
                result["envelope"][0]["estimate"],
                flush=True,
            )
    require(len(proofs) == len(COLLECTIONS), "Incomplete minima")
    if export:
        PROOF.write_text(json.dumps(proofs, sort_keys=True, indent=2) + "\n")
    for tag, values in table.items():
        name = "conduit_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    report(len(sys.argv) == 1)
