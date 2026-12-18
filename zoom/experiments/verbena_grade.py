"""Grade only after both numerical menus and all decisions are sealed."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.poppy_decision import labels
from src.poppy_evaluation import CHANGE, OUTPUT
from src.poppy_learn import target
from src.poppy_store import graph, inventory, read
from src.tulip import digest, save
from src.velocity_store import check_seals
from src.verbena_cost import CONDITIONS, subset
from src.verbena_grade import FOCUS, OTHER, aggregate, compare, summarize

from .poppy_report import results
from .poppy_select import frozen
from .rooted_data import tab
from .verbena_cost import record

FILE = RESULTS / "verbena_books.npz"


def grade(config):
    from .verbena_read import path

    check_seals("POPPY-COMMITTED", "POPPY-TEST-TARGETS", "POPPY-LEARN-CODE", "POPPY-SELECT-CODE")
    ids = []
    values = []
    steps = []
    audits = []
    counts = []
    for r, info, t, p in zip(
        inventory("test"),
        tab("verbena_test_files"),
        read("test_targets"),
        read("test_placements"),
        strict=True,
    ):
        k = r["book"]
        f = path(k)
        check(info["book"] == k and info["sha"] == digest(f) and info["features"] == r["sha"])
        with np.load(f) as z:
            pick = z["pick"]
            details = z["details"]
        layout, _, _, _ = graph(r, False)
        flags = subset(layout.index, details[:, 1])
        prior = frozen(r, p, labels(config))
        a, b, c = aggregate(layout, target(r, t), pick, (config, prior), flags)
        ids.append(int(k))
        counts.append(flags.sum(0))
        values.append(a)
        steps.append(b)
        audits.append(c)
    return dict(
        books=np.asarray(ids),
        quality=np.stack(values),
        steps=np.stack(steps),
        audit=np.stack(audits),
        counts=np.stack(counts),
        metrics=np.asarray(OUTPUT),
        names=np.asarray(FOCUS),
        comparators=np.asarray(OTHER),
        change=np.asarray(CHANGE),
        groups=np.asarray(CONDITIONS),
    )


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals(
        "VERBENA-TEST-READ",
        "VERBENA-PRICES",
        "VERBENA-ORDER-CODE",
        "VERBENA-GRADE-CODE",
        "VERBENA-GRADE-PLAN",
        "VERBENA-PRICE-CODE",
        "POPPY-GRADED",
        "POPPY-GRADE-CODE",
        "POPPY-REPORT-CODE",
    )
    ids, config, rivals, _ = results("test")
    if mode != "export":
        check(FILE.exists())
    if mode != "replay":
        save(FILE, grade(config))
    with np.load(FILE) as z:
        check(
            np.array_equal(z["books"], ids)
            and tuple(z["metrics"]) == OUTPUT
            and tuple(z["change"]) == CHANGE
        )
        check(
            tuple(z["names"]) == FOCUS
            and tuple(z["comparators"]) == OTHER
            and tuple(z["groups"]) == CONDITIONS
        )
        with np.load(RESULTS / "verbena_prices.npz") as g:
            check(np.array_equal(z["counts"], g["counts"]) and np.array_equal(ids, g["books"]))
        a = summarize(z["quality"], z["steps"], z["counts"])
        c = compare(z["quality"], rivals, config)
        d = z["audit"].sum(0)
        rows = [
            dict(criterion=k, questions=row[0], short=row[1], medium=row[2], long=row[3])
            for k, row in zip(OTHER, d, strict=True)
        ]
    record("verbena_quality", mode, a)
    record("verbena_answers", mode, c)
    record("verbena_ties", mode, rows)
    print("verified", mode, len(a), len(c), len(rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
