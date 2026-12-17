"""Physical quotations, paired denominators and predeclared selection on books."""

import sys

import numpy as np

from src.azalea_grade import evaluate
from src.magnolia_display import policy_names
from src.magnolia_grade import select, summaries
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, require
from .guten_enroll import targets
from .guten_marks import labels
from .magnolia_display import restore, selection
from .magnolia_inputs import STORE as HOME
from .rooted_data import tab

SUFFIXES = ("grades", "results", "proof", "bounds")


def main(split):
    names = policy_names(selection(split))
    check_seals(
        "MAGNOLIA-" + split.upper() + "-DISPLAYS",
        "MAGNOLIA-GRADE-CODE",
        "MAGNOLIA-DECISION",
        "MAGNOLIA-DISPLAY-CODE",
        "AZALEA-GRADE-CODE",
        "GUTEN-MATCH",
    )
    head = "magnolia_" + split + "_"
    ref = labels(split)
    output = [[] for _ in SUFFIXES]
    hits = []
    store = []
    for m, r in zip(catalog(split), tab(head + "displays"), strict=True):
        views = restore(m, r)
        shelf, marks, task = targets(m, ref)
        p, lost, ceilings, checked = evaluate(shelf, marks, task, views, names)
        scores = summaries(m["book"], names, p, lost, ceilings, checked, views)
        for group, rows in zip(output, scores, strict=True):
            group.extend(rows)
        hits.append(p[:, :, :, 0])
        store.append(int(m["book"]))
        print(split, len(hits), m["book"], checked, flush=True)
    data = np.stack(hits)
    require(data.shape == ((16 if split == "val" else 60), 30, len(names), 3))
    for k, out in zip(SUFFIXES, output, strict=True):
        write(head + k, out)
    f = HOME / (split + "-scores.npz")
    np.savez_compressed(f, names=np.array(names), hits=data.astype("B"), books=np.array(store))
    with np.load(f) as z:
        require(np.array_equal(z["hits"], data) and np.array_equal(z["names"], names))
    write(
        head + "record",
        [dict(sha=digest(f), bytes=f.stat().st_size, questions=len(data) * 30, views=data.size)],
    )
    if split == "val":
        choice = select(data.sum((0, 1)), names)
        write("magnolia_choice", [choice])
        print(choice)
    print(split, "verified", data.size, sum(r["distinct"] for r in output[-1]))


if __name__ == "__main__":
    main(sys.argv[1])
