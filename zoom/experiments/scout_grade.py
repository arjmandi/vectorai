"""Check every sealed acquisition, then evaluate the learned reader and the larger menu."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_stats import benchmark
from src.data import OUT
from src.overtake_trial import SAME, plan
from src.quotation_benchmark import Comparison
from src.scout import ORDER, PREVIOUS
from src.scout_bench import Extended
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS
from src.yardstick import pack
from src.yardstick_grade import Panel

from . import yardstick_grade as reference
from .common import write
from .observation_log import archive
from .overtake_select import PATH
from .reader_replay import compare, load, records

TABLE = OUT / "scout-totals.npz"
PROOF = OUT / "scout-fixed.json"


def collect():
    from .scout_service import restore
    from .verdict_grade import labels
    from .verdict_service import capture

    rows = records("scout_service")
    logs = records("scout_actions")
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
    archive("scout", outcomes)
    write("scout_counts", counts)
    np.savez_compressed(TABLE, **stats)
    with np.load(TABLE, allow_pickle=False) as t:
        require(all(np.array_equal(v, t[k]) for k, v in stats.items()), "Changed grade file")


def report(export=False):
    data, previous, _ = reference.controls()
    known = json.loads(reference.KNOWN.read_text())
    old = json.loads(reference.PROOF.read_text())
    stored = reference.public()
    input_entries = load("scout")
    require(tuple(input_entries) == ORDER, "Missing reader")
    with np.load(TABLE, allow_pickle=False) as t:
        require(set(t) == set(stored), "Unexpected new inputs")
        totals = dict(t)
    proofs = [] if export else json.loads(PROOF.read_text())
    anchor = plan(json.loads(PATH.read_text()))[SAME][0]
    table = defaultdict(list)
    summary = Comparison(ORDER, (), (), ())
    table["summary"] = list(
        summary.totals(input_entries, records("scout_actions"), records("scout_counts"))
    )
    entries = {**input_entries, **{k: previous[k] for k in PREVIOUS}}
    methods = (*ORDER, *PREVIOUS)
    for i, (k, parts) in enumerate(COLLECTIONS.items()):
        panel = Panel.from_store(k, stored, known, data)
        original = panel.task(anchor)
        extended = Extended.from_store(panel, totals)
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
        name = "scout_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows", TABLE.stat().st_size, "bytes")


def main():
    if len(sys.argv) == 1:
        check_seals(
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
