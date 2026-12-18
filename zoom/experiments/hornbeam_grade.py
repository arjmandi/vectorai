"""Grade only after confirming all answer records and work receipts."""

import sys

import numpy as np

from src.data import squad
from src.hornbeam import HOME
from src.hornbeam_grade import fit, summarize
from src.hornbeam_record import describe
from src.pine_data import receipt
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .common import score, write


def commit(key, rows, act):
    """Public numerical replay has no dependency on the inference device."""
    check(act in ("export", "verify"))
    if act == "export":
        write(key, rows)
    check(receipt(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print(key, act, len(rows), flush=True)


def capture(stage):
    from .hornbeam_read import open_inputs

    check(stage in ("tune", "check"))
    check_seals(
        "HORNBEAM-GRADE-PLAN",
        "HORNBEAM-GRADE-CORE",
        "HORNBEAM-GRADE-CODE",
        "HORNBEAM-TUNE",
        "HORNBEAM-CHECK",
    )
    book, prior = open_inputs(stage)
    work = receipt("hornbeam_" + stage + "_work")
    stores = receipt("hornbeam_" + stage + "_stores")
    file = HOME / (stage + ".npz")
    (r,) = receipt("hornbeam_" + stage + "_reads")
    check(digest(file) == r["sha256"])
    with np.load(file) as f:
        z = dict(f)
    commit("hornbeam_" + stage + "_work", describe(stage, book, prior, z), "verify")
    return book, prior, z, work, stores


def run(stage, act):
    check(act in ("export", "verify", "replay"))
    stem = "hornbeam_" + stage
    if stage == "check":
        check_seals("HORNBEAM-TUNE-SCORES")
        commit("hornbeam_selections", fit(receipt("hornbeam_tune_summary")), "verify")
    if act == "replay":
        check_seals("HORNBEAM-" + stage.upper() + "-SCORES")
        groups = receipt(stem + "_articles")
        rows = receipt(stem + "_summary")
        for r in rows:
            part = [v for v in groups if v["arm"] == r["arm"]]
            check([int(x["article"]) for x in part] == list(range(48)))
            n = sum(int(x["n"]) for x in part)
            check(n == int(r["n"]) == 1024)
            for k in set(part[0]) - {"stage", "arm", "depth", "rate", "method", "article", "n"}:
                check(abs(sum(float(x[k]) for x in part) / n - float(r[k])) < 1e-12)
        print(stem, "replay", len(rows), len(groups))
    else:
        book, prior, z, work, stores = capture(stage)
        rows, groups = summarize(stage, book, prior, z, work, stores, squad(book.data.name), score)
        commit(stem + "_articles", groups, act)
        commit(stem + "_summary", rows, act)
    if stage == "tune":
        commit("hornbeam_selections", fit(rows), "verify" if act == "replay" else act)


if __name__ == "__main__":
    run(*sys.argv[1:])
