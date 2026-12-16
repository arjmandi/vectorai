"""Verify 9,000 new fixed service outputs and compare every selected adaptive reader."""

import json
import sys
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.data import OUT
from src.overtake_trial import ALL, BENCH, PRECEDING, SAME, plan
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS
from src.yardstick import pack
from src.yardstick_grade import Panel

from .common import write
from .overtake_select import PATH
from .reader_replay import compare, load, records

TABLE = OUT / "yardstick-totals.npz"
PROOF = OUT / "yardstick-fixed.json"
KNOWN = OUT / "overtake-fixed.json"


def collect():
    from .verdict_grade import labels
    from .verdict_service import capture
    from .yardstick_service import check_record

    rows = records("yardstick_service")
    require(tuple(t["panel"] for t in rows) == tuple(PANELS), "Missing actions")
    data = {}
    for rec in rows:
        k = rec["panel"]
        y, raw, ids = capture(k)
        code = check_record(k, y, raw, ids, rec)
        data[k] = y, raw, code
    print("verified all orders and winning replies", flush=True)
    stats = {}
    for k in PANELS:
        y, raw, code = data.pop(k)
        book = labels(k, y, raw)
        counts, sums = pack(book, code)
        stats[k + "_counts"] = counts
        stats[k + "_table"] = sums
        print(k, len(counts), sums.shape, flush=True)
        del code, book, y, raw
    np.savez_compressed(TABLE, **stats)
    with np.load(TABLE, allow_pickle=False) as t:
        require(all(np.array_equal(v, t[k]) for k, v in stats.items()), "Changed grade file")


def controls():
    a = load("overtake")
    old = load("tilt")
    data = {k: (a if k in a else old)[k] for k in ALL}
    need = {k: data[k] for k in ALL if k not in BENCH}
    require(all(v in need for v in PRECEDING), "Missing anchors")
    previous = {
        (r["panel"], r["method"]): r for r in records("overtake_expanded") if r["set"] == "all"
    }
    require(len(previous) == len(need) * len(COLLECTIONS), "Earlier envelope incomplete")
    return data, need, previous


def public():
    with np.load(TABLE, allow_pickle=False) as obj:
        require(
            set(obj) == {k + suffix for k in PANELS for suffix in ("_counts", "_table")},
            "Unexpected input",
        )
        return dict(obj)


def report(export=False):
    data, need, previous = controls()
    stats = public()
    old = json.loads(KNOWN.read_text())
    proofs = [] if export else json.loads(PROOF.read_text())
    anchor = plan(json.loads(PATH.read_text()))[SAME][0]
    table = defaultdict(list)
    for i, k in enumerate(COLLECTIONS):
        panel = Panel.from_store(k, stats, old, data)
        task = panel.task(anchor)
        if export:
            proofs.append(panel.solve(task))
        bound, active = panel.audit(task, proofs[i])
        table["limits"].append(bound)
        table["shares"].extend(active)
        w, winners, scores, diag = panel.scores()
        table["depths"].extend(diag)
        table["envelope"].extend(panel.compare((w, winners, scores), need, previous))
        print(k, bound["reads"], len(active), "components", flush=True)
    require(len(proofs) == len(COLLECTIONS), "Missing proof")
    if export:
        PROOF.write_text(json.dumps(proofs, sort_keys=True, indent=2) + "\n")
    for tag, values in table.items():
        name = "yardstick_" + tag
        if export:
            write(name, values)
        compare(records(name), values)
    print("verified", sum(map(len, table.values())), "rows", TABLE.stat().st_size, "bytes")


def main():
    if len(sys.argv) == 1:
        check_seals(
            "YARDSTICK-PLAN",
            "YARDSTICK-SERVICE-CODE",
            "YARDSTICK-SERVICE",
            "YARDSTICK-GRADE-CODE",
            "OVERTAKE-GRADE",
            "OVERTAKE-SERVICE",
            "OVERTAKE-SELECT",
            "TILT-GRADE",
            "OVERTAKE-GRADE-CODE",
            "OVERTAKE-SERVICE-CODE",
        )
        collect()
        report(True)
    else:
        require(sys.argv[1:] == ["verify"], "Use verify to check public tables")
        report()


if __name__ == "__main__":
    main()
