"""Replay the price audit using only public weights of the fixed menu and public article totals."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_stats import benchmark
from src.data import OUT
from src.dividend_bench import audit, enhance, extend
from src.dividend_policy import ORDER, ZERO, plan
from src.overtake_trial import SAME
from src.overtake_trial import plan as older
from src.quotation_benchmark import Comparison
from src.rescue_bench import Voting
from src.scout_bench import Extended
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS
from src.yardstick_grade import Panel

from . import yardstick_grade as reference
from .common import write
from .reader_replay import compare, load, records

PROOF = OUT / "dividend-fixed.json"
COMPARE = ("lift_trade_3_0_1_buffer", "lift_trade_3_4_0_buffer", "lift_trade_3_0_1_cap")
HISTORY = ("word_single_trade_shortfall_cap", "word_single_gain_shortfall_point")


def price_calls(totals, logs):
    index = {(r["panel"], r["method"]): r for r in logs}
    for r in totals:
        k = r["method"]
        parts = COLLECTIONS[r["panel"]]
        values = {
            key: sum(int(index[p, k][key]) for p in parts)
            for key in ("calls", "extra", "discarded")
        }
        require(
            values["discarded"] + r["buy0"] == values["calls"] <= r["n"]
            and values["extra"] == (0 if k.startswith("one_main_") else values["calls"]),
            "Wrong quotation charge",
        )
        r.update(**values, call_rate=values["calls"] / r["n"], extra_rate=values["extra"] / r["n"])


def report(export):
    check_seals(
        "DIVIDEND-PLAN",
        "DIVIDEND-SELECT",
        "DIVIDEND-SERVICE",
        "DIVIDEND-GRADES",
        "DIVIDEND-ANALYSIS",
        "OVERTAKE-GRADE",
        "TILT-GRADE",
        "YARDSTICK-GRADE",
        "SCOUT-GRADE",
        "RESCUE-GRADE",
    )
    choices = plan(json.loads((OUT / "dividend-settings.json").read_bytes()))
    anchor = older(json.loads((OUT / "overtake-settings.json").read_bytes()))[SAME][0]
    prior = json.loads(reference.KNOWN.read_bytes())
    data, _, _ = reference.controls()
    base = reference.public()
    with np.load(OUT / "scout-totals.npz") as f, np.load(OUT / "rescue-totals.npz") as g:
        scout, rescue = dict(f), dict(g)
    old = json.loads((OUT / "rescue-fixed.json").read_bytes())
    proofs = [] if export else json.loads(PROOF.read_bytes())
    records0 = records("dividend_actions")
    exact = records("dividend_exact")
    require(len(exact) == len(ZERO) * len(PANELS), "Missing exact grades")
    ledger = load("dividend")
    require(tuple(ledger) == (*choices, *ZERO), "Missing policies")
    prev, other = load("rescue"), load("scout")
    comparison = Comparison(ORDER, ZERO, (), ())
    summary = list(comparison.totals(ledger, records0, records("dividend_counts")))
    price_calls(summary, records0)
    responses = {**ledger, **{k: prev[k] for k in COMPARE}, **{k: other[k] for k in HISTORY}}
    table = defaultdict(list)
    table["summary"] = summary
    for i, (tag, parts) in enumerate(COLLECTIONS.items()):
        panel = Panel.from_store(tag, base, prior, data)
        word = Extended.from_store(panel, scout)
        access = Voting.from_store(word, rescue)
        origin = access.extend(word.extend(panel.task(anchor)))
        local = {k: [r for r in v if r["panel"] in parts] for k, v in responses.items()}
        task = extend(origin, local, exact)
        if export:
            proofs.append(panel.solve(task))
        bound, active = audit(panel, origin, old[i], task, proofs[i])
        table["limits"].append(bound)
        table["shares"].extend(active)
        new, delta = enhance(panel, access.scores()[0], local)
        table["depths"].append(delta)
        table["envelope"].extend(access.compare(new, local))
        hist, _, paired, decision = benchmark(dict(local, **panel.controls), tuple(responses))
        for name, rows in (("intervals", hist), ("paired", paired), ("decision", decision)):
            table[name].extend(dict(panel=tag, **r) for r in rows)
        print(tag, bound["reads"], len(active), "components", flush=True)
    require(len(proofs) == len(COLLECTIONS), "Missing proofs")
    if export:
        PROOF.write_text(json.dumps(proofs, sort_keys=True, indent=2) + "\n")
    for tag, values in table.items():
        name = "dividend_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    report(len(sys.argv) == 1)
