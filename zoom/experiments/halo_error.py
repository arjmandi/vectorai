"""At the same first source, which alternative words could have helped?"""

import sys

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.data import CACHE, squad
from src.halo_error import VIEWS, evaluate, record, spans
from src.halo_grade import allocate
from src.rank_forecast import opening
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .common import score, write
from .halo_fit import extra, forecast
from .nearby_compare import get
from .nearby_data import BANK, design_set
from .reader_replay import records


def collect():
    d, _ = design_set()
    x = get("field").observe(d.y, d.streams)
    f = forecast(x, extra("check", d)[0])
    chosen = {
        (v, p): s
        for k, v, p, s in allocate(x.values["source"], x.leader, opening(d.y), f)
        if v in VIEWS and k == "missing"
    }
    i, j = np.arange(x.n), x.leader
    with np.load(CACHE / "checks" / "check-input.npz") as t:
        row = t["rows"]
        ids = t["ids"]
    with np.load(BANK / "check_doc.npz") as t:
        ptr = t["ptr"]
        slots = t["slots"]
    doc = ids[i, j]
    proposals = []
    for name in ("main", "qlocal", "qflow"):
        with np.load(BANK / f"check_{name}_anchors.npz") as t:
            require(np.array_equal(ids, t["ids"][row]), "Wrong source")
            proposals.append(t["raw"][row, j, :2].astype(int))
    candidates = spans(*proposals)
    require(np.all(candidates[:, :, 1] <= np.diff(ptr)[doc, None]), "Interval exceeds source")
    start = slots[ptr[doc, None] + candidates[:, :, 0], 0]
    end = slots[ptr[doc, None] + candidates[:, :, 1] - 1, 1]
    require(
        np.array_equal(start[:, 0], d.y["starts"][i, j])
        and np.array_equal(end[:, 0], d.y["ends"][i, j]),
        "Different first words",
    )
    raw = squad("check")
    book = Answers.make(*development("check"))
    require(np.array_equal(doc == raw.labels[row], book.truth[i, 2 * j]), "Incorrect labels")
    quality = np.array(
        [
            [score(raw.docs[q][a:b], raw.refs[r])[1] for a, b in zip(s, t, strict=True)]
            for r, q, s, t in zip(row, doc, start, end, strict=True)
        ],
        dtype="f",
    ).astype(float)
    write("halo_decomposition", record(chosen, book, j, quality))


def main():
    check_seals(
        "HALO-ERROR-PLAN",
        "HALO-PLAN",
        "HALO-FIT-CODE",
        "HALO-GRADE-CODE",
        "HALO-FIT",
        "HALO-GRADE",
        "HALO-ERROR-CODE",
    )
    export = sys.argv[1:] == ["export"]
    require(export or len(sys.argv) == 1, "Use export or no arguments")
    if export:
        collect()
    rows = records("halo_decomposition")
    summary, changes = evaluate(rows)
    previous = {
        (r["view"], int(r["pct"])): r for r in records("halo_summary") if r["gate"] == "missing"
    }
    for r in summary:
        if r["pct"] < 100:
            old = previous[r["view"], r["pct"]]
            require(
                all(
                    abs(r[k] - float(old[v])) < 1e-12
                    for k, v in (("loss", "negative"), ("gain", "positive"), ("first", "f1"))
                ),
                "Wrong comparison",
            )
    for name, table in zip(("halo_errors", "halo_phrases"), (summary, changes), strict=True):
        if export:
            write(name, table)
        for a, b in zip(records(name), table, strict=True):
            require(
                set(a) == set(b)
                and all(
                    a[k] == v if isinstance(v, str) else abs(float(a[k]) - float(v)) < 1e-11
                    for k, v in b.items()
                ),
                "Different results",
            )
    print("verified", len(rows), len(summary), len(changes))


if __name__ == "__main__":
    main()
