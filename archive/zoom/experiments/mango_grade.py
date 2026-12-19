"""One sealed choice on the first queue. Second queue keeps every fixed rival."""

import argparse

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.mango import reopen
from src.mango_grade import ROLES, aggregate, choose, frontier, score_rows, summary
from src.mango_replay import REFERENCE, Tape, offers, paid
from src.mango_stats import intervals
from src.mango_work import read
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import score, write


def collect(stage, which):
    from .ash_grade import sets
    from .ash_read import population

    data, q = population(stage)
    work = read(stage)
    d = reopen(stage)
    check(np.array_equal(q, d["item"]))
    raw, cost = paid(stage, d)
    cheap = offers(d, data.docs)
    tape = Tape.make(d, work, cheap, raw, cost)
    order = np.argsort(-(d["prior"] + 2 * d["locator"][:, :, 2]), axis=1, kind="stable")
    hard = sets(d["ids"] == data.labels[q, None], order)
    _, cluster = np.unique(data.cluster[q], return_inverse=True)
    scores = score_rows(tape, d, data, q, score)
    result = aggregate(d, work, tape, scores, hard, cluster, which)
    for i in [*result["selected"], REFERENCE]:
        tape.verify(i, d, work, cheap, raw, cost)
        tape.verify(i, d, work, cheap, raw, cost, shuffle=True)
    print("verified paid addresses", stage, flush=True)
    return result


def selection(stage):
    if stage == "tune":
        return None
    check_seals("MANGO-TUNE-GRADED")
    rows = table("mango_tune_summary")
    ids = np.array([int(r["index"]) for r in rows if r["role"] in ROLES], "i")
    check(tuple(r["role"] for r in rows if r["role"] in ROLES) == ROLES)
    return ids


def run(stage, action):
    check_seals(
        "MANGO-WORK-PLAN",
        "MANGO-GRADE-CODE",
        "MANGO-WORK-CODE",
        "MANGO-CORE",
        "MANGO-" + stage.upper() + "-BUDGETS",
        "PEAR-REPORT",
        "PEAR-BUDGET",
    )
    if action != "export":
        check_seals("MANGO-" + stage.upper() + "-GRADED")
    which = selection(stage)
    stem = "mango_" + stage + "_"
    path = RESULTS / (stem + "articles.npz")
    if action != "replay":
        data = collect(stage, which)
        check(action == "export" or path.exists())
        save(path, data)
        del data
    with np.load(path) as f:
        d = dict(f)
    if stage == "tune":
        which = choose(d["limit"], d["values"])
    check(np.array_equal(d["selected"], which))
    rows = summary(stage, d)
    (ref,) = [r for r in rows if r["role"] == "reference"]
    (anchor,) = [
        r for r in table("pear_summary") if r["role"] == "reference" and r["stage"] == stage
    ]
    for k, t in (
        ("n", "n"),
        ("late_n", "n_late"),
        ("hard_n", "n_hard"),
        ("exact", "exact"),
        ("f1", "f1"),
        ("source", "source"),
        ("late", "late"),
        ("hard", "hard"),
        ("token_layers", "token_layers"),
        ("attention_pairs", "attention_pairs"),
    ):
        check(abs(ref[k] - float(anchor[t])) < 1e-10, k)
    check(ref["reads"] == 8 and int(anchor["reads"]) == 8 * ref["n"])
    for key, out in (
        ("summary", rows),
        ("floor", frontier(stage, d)),
        ("paired", intervals(stage, d)),
    ):
        if action == "export":
            write(stem + key, out)
        for a, b in zip(out, table(stem + key), strict=True):
            check(a.keys() == b.keys())
            for k, v in a.items():
                check(
                    str(v) == b[k]
                    or (
                        isinstance(v, (float, np.floating))
                        and np.isclose(v, float(b[k]), rtol=1e-10, atol=1e-10)
                    ),
                    k,
                )
    print("verified", stage, action, which, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tune", "check"))
    p.add_argument("action", choices=("export", "verify", "replay"))
    args = p.parse_args()
    run(args.stage, args.action)
