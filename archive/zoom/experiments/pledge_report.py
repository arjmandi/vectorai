"""Audit the fixed comparison, proposal charges and article-level changes from public totals."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_stats import benchmark
from src.data import OUT
from src.dividend_bench import audit, enhance, extend
from src.dividend_policy import PRIMARY as PREVIOUS
from src.dividend_policy import ZERO
from src.overtake_trial import SAME, plan
from src.pledge import NAMES
from src.pledge_bench import EARLIER, costs
from src.quotation_benchmark import Comparison
from src.rescue_bench import Voting
from src.scout_bench import Extended
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS
from src.yardstick_grade import Panel

from . import yardstick_grade as reference
from .common import write
from .dividend_report import price_calls
from .reader_replay import compare, load, records


def report(export):
    check_seals(
        "PLEDGE-PLAN",
        "PLEDGE-SERVICE",
        "PLEDGE-GRADES",
        "PLEDGE-ANALYSIS",
        "DIVIDEND-REPORT",
        "DIVIDEND-GRADES",
        "DIVIDEND-ANALYSIS",
        "OVERTAKE-GRADE",
        "TILT-GRADE",
        "YARDSTICK-GRADE",
        "SCOUT-GRADE",
        "RESCUE-GRADE",
    )
    anchor = plan(json.loads((OUT / "overtake-settings.json").read_bytes()))[SAME][0]
    prior = json.loads(reference.KNOWN.read_bytes())
    data, _, _ = reference.controls()
    base = reference.public()
    with np.load(OUT / "scout-totals.npz") as f, np.load(OUT / "rescue-totals.npz") as g:
        scout, rescue = dict(f), dict(g)
    old = json.loads((OUT / "rescue-fixed.json").read_bytes())
    proofs = json.loads((OUT / "dividend-fixed.json").read_bytes())
    logs = [x for x in records("pledge_actions") if x["panel"] in PANELS]
    ledger = load("pledge")
    previous = load("dividend")
    require(tuple(ledger) == NAMES, "Different proposals")
    earlier = load("rescue")
    responses = dict(ledger, **{PREVIOUS: previous[PREVIOUS], EARLIER: earlier[EARLIER]})
    summary = list(Comparison(NAMES, (), (), ()).totals(ledger, logs, records("pledge_counts")))
    price_calls(summary, logs)
    table = defaultdict(list)
    table["summary"] = summary
    limits = []
    for i, (tag, parts) in enumerate(COLLECTIONS.items()):
        panel = Panel.from_store(tag, base, prior, data)
        word = Extended.from_store(panel, scout)
        access = Voting.from_store(word, rescue)
        origin = access.extend(word.extend(panel.task(anchor)))
        local = {k: [r for r in v if r["panel"] in parts] for k, v in responses.items()}
        fixed = {k: [r for r in previous[k] if r["panel"] in parts] for k in ZERO}
        task = extend(origin, fixed, records("dividend_exact"))
        bound, _ = audit(panel, origin, old[i], task, proofs[i])
        limits.append(bound)
        updated, _ = enhance(panel, access.scores()[0], fixed)
        table["envelope"].extend(access.compare(updated, local))
        hist, _, paired, decision = benchmark(dict(local, **panel.controls), tuple(responses))
        for name, rows in (("intervals", hist), ("paired", paired), ("decision", decision)):
            table[name].extend(dict(panel=tag, **r) for r in rows)
        fees, effects = costs(tag, local, summary, updated[0], decision)
        table["costs"].extend(fees)
        table["effects"].extend(effects)
        print(
            tag,
            bound["reads"],
            "fixed minimum",
            round(effects[0]["original_estimate"], 6),
            flush=True,
        )
    compare(records("dividend_limits"), limits)
    for name, rows in table.items():
        key = "pledge_" + name
        if export:
            write(key, rows)
        compare(records(key), rows)
    print("verified", sum(map(len, table.values())), "rows")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    report(len(sys.argv) == 1)
