"""Permit every possible top-three set for the fine-grid response before scoring."""

import sys

import numpy as np

from src.data import RESULTS
from src.grid_limit import KINDS
from src.grid_limit_score import correct, labels, validate
from src.response_audit import BOOKS, SOURCES, WRITE, check, stamp
from src.tulip import digest
from src.velocity_store import check_seals

from .grid_limit_read import path
from .hop_eval import Evidence
from .response_io import rows, save
from .response_report import saved
from .volume_data import full, gold


def one(b, index, checks):
    meta = Evidence(full(b), gold(b))
    m = len(meta.lengths)
    check(meta.strict.all() and meta.aligned.all() and np.array_equal(meta.needed, meta.hops))
    credited = np.zeros((meta.n, m), bool)
    credited[meta.rows[meta.evid], meta.addr] = True
    report = []
    for w in SOURCES:
        record = index[b, w]
        file = path(b, w)
        check(digest(file) == record["sha"] and int(record["paragraphs"]) == m)
        with np.load(file, allow_pickle=False) as z:
            p = dict(z)
        check(stamp(p) == record["key"] and list(p["names"]) == labels())
        mask = np.unpackbits(p["possible"], axis=-1, count=m).astype(bool)
        for j, k in enumerate(KINDS):
            for h, t in enumerate(WRITE):
                x = mask[j * 2 + h]
                row = checks[b, w, k, t]
                check(stamp({"possible": x}) == row["bound"] and int(row["total"]) == int(x.sum()))
        report.append(correct(p["ordered"], mask, credited))
    hit, bound, count = (np.stack(v, axis=1) for v in zip(*report, strict=True))
    return dict(
        book=np.full(meta.n, b, dtype="i"), hops=meta.hops, hit=hit, bound=bound, count=count
    )


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "GRID-LIMIT-PLAN",
        "GRID-LIMIT-BOUND-PLAN",
        "GRID-LIMIT-CODE",
        "GRID-LIMIT-READ-CODE",
        "GRID-LIMIT-READ",
        "GRID-LIMIT-VERIFIED",
        "GRID-LIMIT-GRADE-CODE",
        "RESPONSE-GRADE-CODE",
        "RESPONSE-GRADED",
        "NOVEL-CONTROLS-INPUTS",
        "NOVEL-CONTROLS-SOURCES",
        "BEARINGS-RANKS",
    )
    if act == "verify":
        check_seals("GRID-LIMIT-PANEL")
    index = {(int(r["book"]), r["writer"]): r for r in rows("response_grid_forecasts")}
    checks = {
        (int(r["book"]), r["writer"], r["velocity"], r["address"]): r
        for r in rows("response_grid_checks")
    }
    check(len(index) == 16 and len(checks) == 64)
    by = [one(b, index, checks) for b in BOOKS]
    out = {k: np.concatenate([a[k] for a in by]) for k in by[0]}
    prior = saved("rank")
    ref = list(prior["labels"]).index("hidden__hidden__hidden__packed")
    pos = list(prior["fields"]).index("any3")
    out.update(
        hidden=prior["values"][:, ref, pos].astype(bool),
        names=np.asarray(labels()),
        writers=np.asarray(SOURCES),
        addresses=np.asarray(WRITE),
        families=np.asarray(KINDS),
    )
    n = validate(out, prior)
    save(RESULTS / "response_grid_panel.npz", out, act)
    print(act, len(by), len(out["book"]), n, stamp(out), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
