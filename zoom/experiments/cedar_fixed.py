"""Once per benchmark, summarize all 1,418 earlier fixed choices per book."""

import sys

import numpy as np

from src.data import OUT
from src.grove import SOURCE
from src.guten import check
from src.velocity_store import check_seals

from .birch_report import source
from .guten_data import catalog
from .reader_replay import records
from .veto_views import arrays, save

FILE = OUT / "cedar-fixed.npz"
OLD = ((SOURCE, "next_1_8_6"), (SOURCE, "second_1_8_5"))
PAIRS = (*OLD, *(("teacher", rule) for _, rule in OLD))
FIXED = 1418


def load():
    check_seals("CEDAR-FIXED-CODE", "CEDAR-FIXED", "BIRCH-REPORT", "BIRCH-REPORT-CODE")
    values = arrays(FILE)
    names = [tuple(x) for x in values.pop("names").tolist()]
    check(len(names) == len(set(names)) == FIXED + len(PAIRS) and tuple(names[FIXED:]) == PAIRS)
    check(values.pop("book").tolist() == [int(m["book"]) for m in catalog("test")])
    check(set(values) == {"hits", "tokens", "macs", "reads", "rounds"})
    ref = {(v["mode"], v["method"]): v for v in records("birch_summary")}
    check({n for n, r in ref.items() if int(r["fixed"])} == set(names[:FIXED]))
    for k, x in values.items():
        check(x.shape == (60, len(names)) and x.dtype.kind in "iu" and (x >= 0).all())
        check([int(ref[n][k]) for n in names] == x.sum(0).tolist())
    return names, values


def main(verify):
    check_seals("CEDAR-PLAN", "CEDAR-FIXED-CODE", "BIRCH-REPORT", "BIRCH-REPORT-CODE")
    if verify:
        check_seals("CEDAR-FIXED")
    names, fixed, other, _, _, h, t, m, r, n, raw, _ = source()
    choices = [*fixed, *other, *PAIRS]
    columns = [names.index(a) for a in choices]
    check(len(choices) == FIXED + 4 and raw.sum() == 2736)
    book = [int(v["book"]) for v in catalog("test")]
    data = dict(book=np.array(book, "i4"), names=np.asarray(choices))
    for k, x in (
        ("hits", h.sum((1, 3))),
        ("tokens", t.sum(1)),
        ("macs", m.sum(1)),
        ("rounds", r.sum(1)),
        ("reads", n.sum(1)),
    ):
        data[k] = x[:, columns].astype("i8")
    save(verify, FILE, data)
    if verify:
        loaded, _ = load()
        check(loaded == choices)
    print("verified", len(book), len(choices), FILE.stat().st_size)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
