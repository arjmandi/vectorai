"""Grade literal and address-level success after freezing an entire partition."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_grade import META, evaluate
from src.petal import check
from src.tulip import HOME, digest, save
from src.tulip_display import policy_names
from src.tulip_grade import CHECKS, COUNT, LABELS, diagnostics, file, restore, select, stats
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab
from .tulip_display import restore as retrieve
from .tulip_display import selection


def main(split):
    check(split in COUNT)
    names = policy_names(selection(split))
    head = "tulip_" + split + "_"
    check_seals(
        "TULIP-" + split.upper() + "-DISPLAYS",
        "TULIP-GRADE-CODE",
        "TULIP-DECISION-PLAN",
        "TULIP-DISPLAY-CODE",
        "TULIP-SCOPE-PLAN",
        "AZALEA-GRADE-CODE",
        "GUTEN-MATCH",
    )
    ref = labels(split)
    books = []
    data = []
    hits = []
    bounds = []
    for m, r in zip(catalog(split), tab(head + "displays"), strict=True):
        t = clock()
        views = retrieve(m, r)
        shelf, marks, task = targets(m, ref)
        p, lost, ceilings, checked = evaluate(shelf, marks, task, views, names)
        extra = diagnostics(shelf, views, names)
        data.append(stats(names, views, p, lost, extra))
        hits.append(p[:, :, :, 0])
        books.append(int(m["book"]))
        row = dict(
            book=m["book"], requests=len(p), views=int(np.prod(p.shape[:3])), distinct=checked
        )
        for j, k in enumerate(("plain", "guard", "whole")):
            row.update({k + "_" + s: v for s, v in zip(META, ceilings[:, j].sum(0), strict=True)})
        bounds.append(row)
        print(split, len(books), m["book"], checked, round(clock() - t, 3), flush=True)
    records = {k: np.stack([r[k] for r in data]) for k in data[0]}
    records.update(
        books=np.asarray(books),
        names=np.asarray(names),
        checks=np.asarray(CHECKS),
        labels=np.asarray(LABELS),
    )
    check(not file(split).exists())
    save(file(split), records)
    confirmed = restore(split, names)
    y = np.stack(hits)
    check(y.shape == (COUNT[split], 30, len(names), 3))
    check(np.array_equal(confirmed["totals"][..., 0], y.sum(1)))
    private = HOME / (split + "-scores.npz")
    save(private, dict(names=np.asarray(names), hits=y.astype("B"), books=np.array(books)))
    write(
        head + "record",
        [
            dict(
                sha=digest(private),
                bytes=private.stat().st_size,
                questions=len(books) * 30,
                views=y.size,
            )
        ],
    )
    write(head + "bounds", bounds)
    if split == "val":
        choice = select(y.sum((0, 1)), names)
        write("tulip_choice", [choice])
        print(choice, flush=True)
    print(split, "verified", y.size, sum(r["distinct"] for r in bounds))


if __name__ == "__main__":
    main(sys.argv[1])
