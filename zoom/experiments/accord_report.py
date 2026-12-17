"""Reconstruct the competitive frontier using public per-article sums and fixed proofs."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.accord import NAMES
from src.accord_bench import RIVALS, Added, cost
from src.beacon import require
from src.beacon_stats import benchmark
from src.data import OUT
from src.dividend_bench import enhance, extend
from src.dividend_policy import ZERO
from src.overtake_trial import SAME, plan
from src.pledge_bench import EARLIER
from src.quotation_benchmark import Comparison
from src.rescue_bench import Voting
from src.scout_bench import Extended
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS
from src.yardstick_grade import Panel

from . import yardstick_grade as reference
from .common import write
from .dividend_report import price_calls
from .reader_replay import compare, load, records

PROOF = OUT / "accord-fixed.json"


def readers():
    prior, bids = load("rescue"), load("pledge")
    history = {k: (prior if k == EARLIER else bids)[k] for k in RIVALS[1:]}
    actions = [r for r in records("accord_actions") if r["method"] in NAMES]
    ledger = load("accord")
    require(tuple(ledger) == NAMES, "Missing readers")
    summary = list(Comparison(NAMES, (), (), ()).totals(ledger, actions, records("accord_counts")))
    price_calls(summary, actions)
    return dict(ledger, **history), summary


def report(export):
    check_seals(
        "ACCORD-PLAN",
        "ACCORD-SERVICE",
        "ACCORD-GRADES",
        "ACCORD-ANALYSIS",
        "ACCORD-GRADE-CODE",
        "PLEDGE-GRADES",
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
    original = json.loads((OUT / "dividend-fixed.json").read_bytes())
    data, _, _ = reference.controls()
    base = reference.public()
    stores = {}
    for stem in ("scout", "rescue", "accord"):
        with np.load(OUT / (stem + "-totals.npz")) as f:
            stores[stem] = dict(f)
    proofs = [] if export else json.loads(PROOF.read_bytes())
    free = load("dividend")
    exact = records("dividend_exact")
    table = defaultdict(list)
    entries, table["summary"] = readers()
    for i, (tag, parts) in enumerate(COLLECTIONS.items()):
        panel = Panel.from_store(tag, base, prior, data)
        word = Extended.from_store(panel, stores["scout"])
        vote = Voting.from_store(word, stores["rescue"])
        fixed = {k: [r for r in free[k] if r["panel"] in parts] for k in ZERO}
        earlier = extend(vote.extend(word.extend(panel.task(anchor))), fixed, exact)
        added = Added.from_store(panel, stores["accord"])
        task = added.extend(earlier)
        if export:
            proofs.append(panel.solve(task))
        bound, share = added.verify(earlier, original[i], task, proofs[i])
        table["limits"].append(bound)
        table["shares"].extend(share)
        updated, audit = added.scores(enhance(panel, vote.scores()[0], fixed)[0])
        table["depths"].extend(audit)
        local = {k: [r for r in v if r["panel"] in parts] for k, v in entries.items()}
        table["envelope"].extend(vote.compare(updated, local))
        table["costs"].extend(cost(tag, local, updated[0], table["summary"]))
        history, _, paired, decisions = benchmark(dict(local, **panel.controls), tuple(entries))
        for name, result in (("intervals", history), ("paired", paired), ("decision", decisions)):
            table[name].extend(dict(panel=tag, **r) for r in result)
        print(tag, "fixed", bound["reads"], "rule", decisions[0], flush=True)
    require(len(proofs) == len(COLLECTIONS), "Lost certificate")
    if export:
        PROOF.write_text(json.dumps(proofs, sort_keys=True, indent=2) + "\n")
    for tag, values in table.items():
        name = "accord_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    report(len(sys.argv) == 1)
