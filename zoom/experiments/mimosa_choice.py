"""Evaluate the previously committed distributions. No model selection on test."""

import sys

import numpy as np

from src.guten import check
from src.mimosa_compare import choose, paired, summary
from src.mimosa_forecast import marks, measure, receipt
from src.sumac_data import table
from src.velocity_store import check_seals

from .mimosa_fit import lock
from .mimosa_forecast import forecasts, options
from .mimosa_reader import commit


def verified(part):
    check_seals("MIMOSA-" + part.upper() + "-FORECAST", "MIMOSA-CHOICE-CODE")
    return table("mimosa_" + part + "_forecast")


def check_read(row, actual):
    check(row == {k: str(v) for k, v in actual.items()}, "An ungraded prediction changed")


def grade(part, menu, ledger):
    from .guten_data import catalog
    from .guten_enroll import targets
    from .guten_marks import labels

    lock(part)
    keys = labels(part)
    meta = {int(r["book"]): r for r in catalog(part)}
    gradebook = []
    previous = None
    for row, (y, s, logits, features) in zip(ledger, forecasts(part, menu), strict=True):
        if previous != y.id:
            _, _, task = targets(meta[y.id], keys)
            truth, stats = marks(y, task.spans)
            previous = y.id
            ref = y.ptr.copy(), y.anchor.copy()
        check(np.array_equal(ref[0], y.ptr) and np.array_equal(ref[1], y.anchor))
        actual, result = receipt(y, s, logits, features, truth)
        check_read(row, actual)
        metrics = measure(truth, stats, result)
        gradebook.append(dict(book=y.id, option=s.name, **metrics))
    return gradebook


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify", "replay"))
    menu = options(part)
    ledger = verified(part)
    if act != "export":
        check_seals("MIMOSA-" + part.upper() + "-CHOICE")
    prefix = "mimosa_" + part
    if act != "replay":
        data = grade(part, menu, ledger)
        commit(prefix + "_grades", data, act)
    data = table(prefix + "_grades")
    book_ids = [int(r["book"]) for r in table("guten_data") if r["split"] == part]
    rows = []
    for a, b in zip(ledger, data, strict=True):
        check(all(a[k] == b[k] for k in ("book", "option", "questions")))
        rows.append({**a, **b})
    sums, totals = summary(rows, menu, book_ids)
    commit(prefix + "_probability", sums, act)
    if part == "val":
        commit("mimosa_choice", choose(sums), act)
    else:
        commit("mimosa_probability_paired", paired(totals, menu), act)


if __name__ == "__main__":
    run(*sys.argv[1:])
