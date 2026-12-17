"""Check every sealed acquisition, then evaluate the learned reader and the larger menu."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_stats import benchmark
from src.chime_fit import positions
from src.data import OUT
from src.overtake_trial import SAME, plan
from src.quotation_benchmark import Comparison
from src.rescue import VIEWS
from src.rescue_bench import Voting
from src.rescue_grade import breakdown, diagnostics, forecast, stages
from src.rescue_policy import ORDER
from src.scout import CAP as CAPPED
from src.scout import PREVIOUS
from src.scout import PRIMARY as BASE
from src.scout_bench import Extended
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS
from src.yardstick import pack
from src.yardstick_grade import Panel

from . import scout_grade as previous_trial
from . import yardstick_grade as reference
from .common import write
from .observation_log import archive
from .overtake_select import PATH
from .reader_replay import compare, load, records

TABLE = OUT / "rescue-totals.npz"
PROOF = OUT / "rescue-fixed.json"


def collect():
    from .nearby_stream import questions, streams
    from .rescue_estimate import initial
    from .rescue_service import restore
    from .scout_select import features

    queries = questions()
    phases = []
    estimates = []
    from .verdict_grade import labels
    from .verdict_service import capture

    rows = records("rescue_service")
    logs = records("rescue_actions")
    require(tuple(t["panel"] for t in rows) == tuple(PANELS), "Missing actions")
    data = {}
    for rec in rows:
        k = rec["panel"]
        y, raw, ids = capture(k)
        items, codes = restore(rec, logs, y, ids, raw)
        data[k] = y, raw, items, codes
    print("verified all orders and winning replies", flush=True)
    stats = {}
    outcomes = defaultdict(list)
    counts = []
    for panel in PANELS:
        y, raw, items, codes = data.pop(panel)
        book = labels(panel, y, raw)
        phases.extend(dict(panel=panel, **t) for t in breakdown(book, items))
        words = streams(panel, y, queries)
        matches = features(panel, y)
        opinions = {}
        for view in VIEWS:
            rich, weak = initial(y, words, matches, view)
            opinions[view, "source"] = (weak.source, rich.values["source"])
            opinions[view, "paid"] = tuple(
                obj.after(*positions(y), raw.reshape(-1, 7)).reshape(-1, 8) for obj in (weak, rich)
            )
        estimates.extend(dict(panel=panel, **t) for t in forecast(book, opinions))
        del opinions, rich, weak, matches, words
        denom, sums = pack(book, codes)
        stats[panel + "_counts"] = denom
        stats[panel + "_table"] = sums
        for key, a in items.items():
            value = book.score(a.act.mask, a.code)
            require(np.array_equal(a.act.billed, value["tokens"]), "Wrong bill")
            outcomes[key].extend(dict(panel=panel, method=key, **t) for t in book.by_article(value))
            levels = np.bincount(SIZE[a.act.mask], minlength=9)
            counts.append(
                dict(panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(levels)})
            )
        print(panel, len(denom), sums.shape, flush=True)
        del codes, items, book, y, raw
    write("rescue_paths", phases)
    write("rescue_forecasts", estimates)
    archive("rescue", outcomes)
    write("rescue_counts", counts)
    np.savez_compressed(TABLE, **stats)
    with np.load(TABLE, allow_pickle=False) as t:
        require(all(np.array_equal(v, t[k]) for k, v in stats.items()), "Changed grade file")


def report(export=False):
    data, previous, _ = reference.controls()
    known = json.loads(reference.KNOWN.read_text())
    old = json.loads(previous_trial.PROOF.read_text())
    with np.load(previous_trial.TABLE, allow_pickle=False) as t:
        prior_tables = dict(t)
    old_responses = load("scout")
    comparators = (
        BASE,
        CAPPED,
        "word_single_trade_shortfall_cap",
        "word_single_gain_shortfall_point",
    )
    paths = records("rescue_paths")
    opinions = records("rescue_forecasts")
    stored = reference.public()
    input_entries = load("rescue")
    require(tuple(input_entries) == ORDER, "Missing reader")
    with np.load(TABLE, allow_pickle=False) as t:
        require(set(t) == set(stored), "Unexpected new inputs")
        totals = dict(t)
    proofs = [] if export else json.loads(PROOF.read_text())
    anchor = plan(json.loads(PATH.read_text()))[SAME][0]
    table = defaultdict(list)
    summary = Comparison(ORDER, (), (), ())
    table["summary"] = list(
        summary.totals(input_entries, records("rescue_actions"), records("rescue_counts"))
    )
    stats = {(r["panel"], r["method"]): r for r in table["summary"]}
    entries = {
        **input_entries,
        **{k: old_responses[k] for k in comparators},
        **{k: previous[k] for k in PREVIOUS},
    }
    methods = (*ORDER, *comparators, *PREVIOUS)
    for i, (k, parts) in enumerate(COLLECTIONS.items()):
        panel = Panel.from_store(k, stored, known, data)
        before = Extended.from_store(panel, prior_tables)
        original = before.extend(panel.task(anchor))
        extended = Voting.from_store(before, totals)
        table["stages"].extend(stages(paths, k, parts, stats))
        table["calibration"].extend(diagnostics(opinions, k, parts))
        task = extended.extend(original)
        if export:
            proofs.append(panel.solve(task))
        bound, active = extended.audit(original, old[i], task, proofs[i])
        table["limits"].append(bound)
        table["shares"].extend(active)
        local = {key: [r for r in rows if r["panel"] in parts] for key, rows in entries.items()}
        inputs, diag = extended.scores()
        table["depths"].extend(diag)
        table["envelope"].extend(extended.compare(inputs, local))
        hist, _, paired, decision = benchmark(dict(local, **panel.controls), methods)
        for tag, values in (("intervals", hist), ("paired", paired), ("decision", decision)):
            table[tag].extend(dict(panel=k, **r) for r in values)
        print(k, bound["reads"], len(active), "components", flush=True)
    require(len(proofs) == len(COLLECTIONS), "Missing proof")
    if export:
        PROOF.write_text(json.dumps(proofs, sort_keys=True, indent=2) + "\n")
    for tag, values in table.items():
        name = "rescue_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows", TABLE.stat().st_size, "bytes")


def main():
    if len(sys.argv) == 1:
        check_seals(
            "RESCUE-PLAN",
            "RESCUE-FIT",
            "RESCUE-FIT-CODE",
            "RESCUE-SELECT",
            "RESCUE-SELECT-CODE",
            "RESCUE-SERVICE",
            "RESCUE-SERVICE-CODE",
            "RESCUE-GRADE-CODE",
            "SCOUT-GRADE",
            "SCOUT-PLAN",
            "SCOUT-SERVICE-CODE",
            "SCOUT-SERVICE",
            "SCOUT-GRADE-CODE",
            "SCOUT-SELECT",
            "SCOUT-SELECT-CODE",
            "YARDSTICK-GRADE",
            "YARDSTICK-GRADE-CODE",
            "OVERTAKE-GRADE",
            "OVERTAKE-SELECT",
            "TILT-GRADE",
            "OVERTAKE-GRADE-CODE",
        )
        collect()
        report(True)
    else:
        require(sys.argv[1:] == ["verify"], "Use verify to check public tables")
        report()


if __name__ == "__main__":
    main()
