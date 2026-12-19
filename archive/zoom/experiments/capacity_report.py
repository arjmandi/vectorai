"""Replay queue reallocations and fixed competition using only aggregate results."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.accord import PRIMARY as PREVIOUS
from src.accord_bench import Added
from src.beacon import require
from src.beacon_stats import benchmark
from src.capacity import MAIN, NAMES, PRIMARY, STUDIES
from src.capacity_bench import ALL, Fixed, assess, verify
from src.data import OUT
from src.dividend_bench import enhance, extend
from src.dividend_policy import PRIMARY as EARLY
from src.dividend_policy import ZERO
from src.overtake_trial import SAME, plan
from src.pledge import PRIMARY as SURPLUS
from src.pledge_bench import EARLIER
from src.quotation_benchmark import Comparison
from src.rescue_bench import Voting
from src.rescue_grade import stages
from src.scout_bench import Extended
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS
from src.yardstick_grade import Panel

from . import yardstick_grade as reference
from .common import write
from .dividend_report import price_calls
from .reader_replay import compare, load, records

PROOF = OUT / "capacity-fixed.json"


def readers():
    ledger = load("capacity")
    require(tuple(ledger) == NAMES and NAMES[0] == MAIN[0] == PRIMARY, "Different trials")
    actions = records("capacity_actions")
    summary = list(
        Comparison(NAMES, (), (), ()).totals(ledger, actions, records("capacity_counts"))
    )
    price_calls(summary, actions)
    require(all(t["n"] == t["calls"] == t["extra"] for t in summary), "Unexpected proposal charge")
    entries = {k: ledger[k] for k in MAIN}
    for topic, key in (
        ("accord", PREVIOUS),
        ("dividend", EARLY),
        ("pledge", SURPLUS),
        ("rescue", EARLIER),
    ):
        entries[key] = load(topic)[key]
    return ledger, entries, summary


def certify_batches():
    rounds = defaultdict(list)
    for r in records("capacity_rounds"):
        v = rounds[r["panel"], r["run"]]
        require(int(r["round"]) == len(v) + 1 and int(r["count"]) > 0, "Invalid synchronization")
        v.append(int(r["count"]))
    info = {(r["panel"], r["run"]): r for r in records("capacity_batches")}
    require(
        set(rounds) == set(info) == {(k, z) for k in PANELS for z in STUDIES}, "Missing batches"
    )
    for (p, name), r in info.items():
        n = PANELS[p]
        _, budget, size = STUDIES[name]
        use = size or n
        k, t = divmod(n, use)
        count = rounds[p, name]
        require(
            int(r["n"]) == n
            and int(r["size"]) == use
            and int(r["queues"]) == k + int(t > 0)
            and int(r["issued"]) == sum(count) == k * (use * budget // 16) + t * budget // 16
            and int(r["first"]) == count[0]
            and int(r["rounds"]) == len(count)
            and int(r["largest"]) == max(count)
            and int(r["below32"]) == sum(v for v in count if v < 32),
            "Changed queue spending",
        )


def prepare():
    anchor = plan(json.loads((OUT / "overtake-settings.json").read_bytes()))[SAME][0]
    prior = json.loads(reference.KNOWN.read_bytes())
    original = json.loads((OUT / "accord-fixed.json").read_bytes())
    data, _, _ = reference.controls()
    base = reference.public()
    stores = {}
    for stem in ("scout", "rescue", "accord", "capacity"):
        with np.load(OUT / (stem + "-totals.npz")) as f:
            stores[stem] = dict(f)
    exact = records("dividend_exact")
    bank = load("dividend")
    for i, (tag, parts) in enumerate(COLLECTIONS.items()):
        panel = Panel.from_store(tag, base, prior, data)
        word = Extended.from_store(panel, stores["scout"])
        vote = Voting.from_store(word, stores["rescue"])
        zero = {k: [r for r in bank[k] if r["panel"] in parts] for k in ZERO}
        first = extend(vote.extend(word.extend(panel.task(anchor))), zero, exact)
        added = Added.from_store(panel, stores["accord"])
        previous = added.extend(first)
        new = Fixed.from_store(panel, stores["capacity"])
        task = new.extend(previous)
        earlier = added.scores(enhance(panel, vote.scores()[0], zero)[0])[0]
        scores, details = new.scores(earlier)
        yield panel, parts, previous, original[i], task, scores, details


def report(export):
    check_seals(
        "CAPACITY-PLAN",
        "CAPACITY-CODE",
        "CAPACITY-SERVICE",
        "CAPACITY-AUDIT",
        "CAPACITY-GRADES",
        "CAPACITY-GRADE-CODE",
        "CAPACITY-ANALYSIS",
        "ACCORD-GRADES",
        "ACCORD-ANALYSIS",
        "ACCORD-REPORT",
        "PLEDGE-GRADES",
        "DIVIDEND-GRADES",
        "DIVIDEND-REPORT",
        "DIVIDEND-ANALYSIS",
        "RESCUE-GRADE",
        "SCOUT-GRADE",
        "YARDSTICK-GRADE",
        "OVERTAKE-GRADE",
        "TILT-GRADE",
    )
    certify_batches()
    full, entries, summary = readers()
    index = {(v["panel"], v["method"]): v for v in summary}
    paths = records("capacity_paths")
    proofs = [] if export else json.loads(PROOF.read_bytes())
    table = defaultdict(list)
    table["summary"] = summary
    with np.load(OUT / "capacity-shifts.npz") as f:
        adjustments = dict(f)
    require(tuple(adjustments) == tuple(COLLECTIONS), "Missing distributions")
    for i, (panel, parts, previous, old, task, inputs, details) in enumerate(prepare()):
        tag = panel.name
        if export:
            proofs.append(panel.solve(task))
        bound, share = verify(panel, previous, old, task, proofs[i], ALL)
        table["limits"].append(bound)
        table["shares"].extend(share)
        table["depths"].extend(details)
        local = {k: [r for r in v if r["panel"] in parts] for k, v in entries.items()}
        result = assess(tag, local, MAIN, adjustments[tag], inputs)
        for k, v in result.items():
            table[k].extend(v)
        fixed = {k: [r for r in v if r["panel"] in parts] for k, v in full.items()}
        out = benchmark(dict(fixed, **panel.controls), NAMES)
        table["frozen"].extend(dict(panel=tag, **r) for r in out[-1])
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
        name = "capacity_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    report(len(sys.argv) == 1)
