"""Report ordinary behavior before any diagnostics using inaccessible replies."""

import json

from src.beacon import require
from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.chime_fit import Observation
from src.chime_grade import REFERENCES, commit, inspect, queue
from src.chime_policy import configurations
from src.data import OUT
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
    return configurations(json.loads((OUT / "chime-settings.json").read_text()))


def rerun():
    n = check("chime", REFERENCES, queue(rules()))
    known = {(r["method"], r["panel"]): r for r in records("chime_summary")}
    seen = set()
    for r in records("chime_actions"):
        index = r["method"], r["panel"]
        item = known[index]
        require(
            index not in seen
            and int(r["reads"]) == sum(i * int(item["buy" + str(i)]) for i in range(9))
            and int(r["paid"]) == int(r["n"]) - int(item["buy0"]),
            "Incorrect cost",
        )
        n += 1
        seen.add(index)
    require(len(seen) == 492, "Missing receipts")
    print("verified", n, "rows and receipt checks")


def main():
    check_seals(
        "CHIME-PLAN",
        "CHIME-FIT-CODE",
        "CHIME-FIT",
        "CHIME-CORE-CODE",
        "CHIME-SELECT-CODE",
        "CHIME-SELECT",
        "CHIME-TEST-CODE",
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
        answers, rows, changes = commit(panel, est, view, raw, jobs, True)
        receipts.extend(rows)
        contrasts.extend(changes)
        actions[panel] = {k: (x.mask, x.bill) for k, x in answers.items()}
        del answers, y, est, view, raw
    write("chime_actions", receipts)
    write("chime_contrasts", contrasts)
    evidence = Articles()
    extra = []
    marks = {q["panel"]: q for q in records("beacon_receipts")}
    for panel in PANELS:
        y, est, view, raw = features(panel)
        d = read(panel, "marks", marks[panel])
        ledger = build(y, raw, d["scores"], d["source"], d["article"])
        for k, (bits, bill) in actions[panel].items():
            evidence.add(panel, k, ledger, bits, bill)
        extra.extend(inspect(panel, view, est, raw, d["source"]))
        del y, est, view, raw, ledger
        print(panel, len(actions[panel]), "graded", flush=True)
    write("chime_calibration", extra)
    print("published", evidence.publish("chime", REFERENCES, queue(jobs)), "article checks")
    rerun()


if __name__ == "__main__":
    main()
