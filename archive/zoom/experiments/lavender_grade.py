"""Reselect direct ensembles at every width, including an unchanging answer control."""

import sys

import numpy as np

from src.clover_grade import METRICS, TALLY, aggregate, summaries, verify
from src.data import RESULTS
from src.guten import check
from src.lavender_fit import policy
from src.lavender_grade import changes, compare, pools
from src.lilac import ANSWERS
from src.lilac_grade import evaluate
from src.myrtle_grade import METHODS
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .clover_grade import get
from .common import write


def earlier():
    with np.load(RESULTS / "myrtle_passages.npz") as f:
        d = dict(f)
    verify(d)
    return [(METHODS, d), *[get(model, "test", "replay") for model in ("bluebell", "daisy")]]


def output(key, rows, action):
    name = "lavender_" + key
    if action == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", action, name, len(rows), flush=True)


def validate(raw, y, report, ps, chosen):
    rows = summaries(ps, report, "test")
    ids = sorted({int(x["index"]) for x in chosen})
    for k in range(4):
        t = {ps[j].name: [ANSWERS[i] for i in y[:, k, j]] for j in ids}
        independent = evaluate(raw, "test", t)
        for j in ids:
            direct = rows[j * 4 + k]
            same = [r for r in independent if r["method"] == ps[j].name]
            for key in (*METRICS, *TALLY[:3], *TALLY[7:], "uncovered"):
                check(sum(t[key] for t in same) == direct[key])
    return rows


def run(action):
    check(action in ("export", "verify", "replay"))
    check_seals(
        "MYRTLE-GRADED",
        "CLOVER-BLUEBELL-COMPARISONS",
        "CLOVER-DAISY-COMPARISONS",
        "CLOVER-GRADE-CODE",
        "CLOVER-GRADE-CORE",
        "MYRTLE-GRADE-CODE",
        "LAVENDER-PLAN",
        "LAVENDER-FIT-PLAN",
        "LAVENDER-FIT-CORE",
        "LAVENDER-FIT-CODE",
        "LAVENDER-DEV-VOTES",
        "LAVENDER-TEST-VOTES",
        "LAVENDER-GRADE-CORE",
        "LAVENDER-GRADE-CODE",
    )
    if action != "export":
        check_seals("LAVENDER-GRADED")
    chosen = table("lavender_dev_choice")
    prior = earlier()
    check(sum(len(ps) for ps, _ in prior) == 462)
    tags = [r["tag"] for r in table("lavender_test_fit")]
    readers = [policy(t, k) for k in (False, True) for t in tags]
    loc = RESULTS / "lavender_passages.npz"
    if action != "replay":
        from .lavender_fit import archive
        from .lilac_inputs import dataset

        check_seals("LILAC-INPUTS", "LILAC-INPUT-CODE", "LAVENDER-TEST-SCORES")
        ps, y = archive("test")
        check(readers == ps)
        data = dataset("test")
        d = aggregate(data, y)
        verify(d)
        dec, _ = pools([(ps, d), *prior], chosen)
        output("changes", changes(data, y, dec), action)
        validate(data, y, d, ps, chosen)
        check(action == "export" or loc.exists())
        save(loc, d)
    with np.load(loc) as f:
        report = dict(f)
    verify(report)
    check(len(readers) == 360 and list(report["count"].sum(axis=0)[:4]) == [7240, 7240, 2057, 1402])
    check(len(report["count"]) == 700 and int(report["open"]) == 89)
    output("summary", summaries(readers, report, "test"), action)
    out = compare([(readers, report), *prior], chosen)
    output("paired", out, action)


if __name__ == "__main__":
    run(*sys.argv[1:])
