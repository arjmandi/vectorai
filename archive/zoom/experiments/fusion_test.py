"""Commit every service first and check forecasts separately before grading."""

import json

from src.beacon import require
from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.chime_fit import Observation
from src.data import OUT
from src.fusion_grade import REFERENCES, commit, diagnostic, queue, reference
from src.fusion_policy import labels
from src.trail_policy import laws
from src.velocity_store import check_seals

from .beacon_grade import observed, predictions, single
from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .lantern_fit import recover as previous
from .observation_log import Articles
from .observation_log import rerun as check
from .reader_replay import records


def rules():
    return labels(json.loads((OUT / "fusion-settings.json").read_text()))


def parity(rows, old, grades=None):
    ref = {(r["method"], r["panel"]): r for r in old}
    keys = set()
    for r in rows:
        other = reference(r["method"])
        if other is None:
            continue
        index = other, r["panel"]
        columns = (
            ("reads", "paid", "n", "mask_sha", "order_sha")
            if grades is None
            else (
                "n",
                "reads",
                "tokens",
                "equal",
                "f1",
                "source",
                "late",
                "hard",
                *("buy" + str(i) for i in range(9)),
            )
        )
        require(
            index not in keys and all(str(r[k]) == str(ref[index][k]) for k in columns),
            "Earlier time policy not recovered " + str(index),
        )
        keys.add(index)
    return len(keys)


def rerun():
    n = check("fusion", REFERENCES, queue(rules()))
    existing = records("fusion_summary")
    known = {(r["method"], r["panel"]): r for r in existing}
    seen = set()
    rows = records("fusion_actions")
    for r in rows:
        index = r["method"], r["panel"]
        item = known[index]
        require(
            index not in seen
            and int(r["reads"]) == sum(i * int(item["buy" + str(i)]) for i in range(9))
            and int(r["paid"]) == int(r["n"]) - int(item["buy0"])
            and int(r["first_two"]) == int(r["paid"]) - int(item["buy1"])
            and int(r["third"]) == int(r["first_two"]) - int(item["buy2"])
            and abs(float(item["tokens"]) * int(r["n"]) - int(r["tokens"])) < 1e-6,
            "Incorrect cost",
        )
        n += 1
        seen.add(index)
    a = parity(rows, records("chime_actions"))
    b = parity(existing, records("chime_summary"), True)
    require(len(seen) == 432 and a == 48 and b == 64, "Missing receipts or reconciliation")
    print("verified", n + a + b, "rows and receipt checks including", a + b, "prior comparisons")


def main():
    check_seals(
        "FUSION-PLAN",
        "FUSION-CORE-CODE",
        "FUSION-SELECT-CODE",
        "FUSION-SELECT",
        "FUSION-TEST-CODE",
        "CHIME-PLAN",
        "CHIME-FIT-CODE",
        "CHIME-FIT",
        "CHIME-CORE-CODE",
        "CHIME-TEST-CODE",
        "CHIME-TEST",
        "PRISM-TEST",
        "PRISM-DESIGN-CODE",
        "TRAIL-TEST",
        "TRAIL-SELECT-CODE",
        "TRAIL-CORE-CODE",
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-FIT",
        "BEACON-TEST",
        "LANTERN-TEST",
        "LANTERN-FIT",
    )
    jobs = rules()
    cheap = frozen()
    conditional = previous()
    direct = recover()
    actions = {}
    receipts, contrasts = [], []

    def features(panel):
        row = single(panel)
        y = observed(panel, row)
        est = cheap(y)
        return y, est, Observation(y, laws(est, conditional, y), direct), predictions(panel, row, y)

    for panel in PANELS:
        y, est, view, raw = features(panel)
        answers, rows, changes = commit(panel, est, view, raw, jobs)
        receipts.extend(rows)
        contrasts.extend(changes)
        actions[panel] = {k: (x.mask, x.billed) for k, x in answers.items()}
        del answers, y, est, view, raw
        print(panel, len(rows), "committed", flush=True)
    require(parity(receipts, records("chime_actions")) == 48, "Cannot reproduce old decisions")
    write("fusion_actions", receipts)
    write("fusion_contrasts", contrasts)
    marks = {q["panel"]: q for q in records("beacon_receipts")}
    extra = []
    for panel in PANELS:
        y, est, view, raw = features(panel)
        source = read(panel, "marks", marks[panel])["source"]
        extra.extend(diagnostic(panel, est, view, raw, source))
        del y, est, view, raw, source
    require(len(extra) == 630, "Missing prefix estimates")
    write("fusion_calibration", extra)
    evidence = Articles()
    for panel in PANELS:
        row = single(panel)
        y = observed(panel, row)
        raw = predictions(panel, row, y)
        d = read(panel, "marks", marks[panel])
        ledger = build(y, raw, d["scores"], d["source"], d["article"])
        for k, (bits, bill) in actions[panel].items():
            evidence.add(panel, k, ledger, bits, bill)
        del y, raw, ledger
        print(panel, len(actions[panel]), "graded", flush=True)
    print("published", evidence.publish("fusion", REFERENCES, queue(jobs)), "article checks")
    rerun()


if __name__ == "__main__":
    main()
