"""Unseal marks only after every corresponding physical display has been fixed."""

import sys

import numpy as np

from src.azalea_grade import evaluate
from src.gardenia_display import policy_names
from src.gardenia_grade import losses, select, summaries
from src.guten import check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .gardenia_display import restore, selection
from .gardenia_predict import restore as predictions
from .gardenia_read import HOME
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab

SUFFIXES = ("grades", "results", "proof", "bounds", "losses")


def main(split):
    names = policy_names(selection(split))
    check_seals(
        "GARDENIA-" + split.upper() + "-DISPLAYS",
        "GARDENIA-" + split.upper() + "-FORECASTS",
        "GARDENIA-GRADE-CODE",
        "GARDENIA-DECISION-PLAN",
        "GARDENIA-DISPLAY-CODE",
        "GARDENIA-FIT-CODE",
        "GARDENIA-FLOW-CODE",
        "GARDENIA-FORECAST-CODE",
        "AZALEA-GRADE-CODE",
        "GUTEN-MATCH",
    )
    head = "gardenia_" + split + "_"
    ref = labels(split)
    output = [[] for _ in SUFFIXES]
    hits = []
    store = []
    for m, r, q in zip(
        catalog(split), tab(head + "displays"), tab(head + "forecasts"), strict=True
    ):
        check(r["forecast"] == q["sha"])
        views = restore(m, r)
        shelf, marks, task = targets(m, ref)
        p, lost, ceilings, checked = evaluate(shelf, marks, task, views, names)
        scores = summaries(m["book"], names, p, lost, ceilings, checked, views)
        grades = losses(m["book"], predictions(m, q), task)
        for group, rows in zip(output, (*scores, grades), strict=True):
            group.extend(rows)
        hits.append(p[:, :, :, 0])
        store.append(int(m["book"]))
        print(split, len(hits), m["book"], checked, flush=True)
    data = np.stack(hits)
    check(data.shape == ((16 if split == "val" else 60), 30, len(names), 3))
    for k, out in zip(SUFFIXES, output, strict=True):
        write(head + k, out)
    f = HOME / (split + "-scores.npz")
    np.savez_compressed(f, names=np.array(names), hits=data.astype("B"), books=np.array(store))
    with np.load(f) as z:
        check(np.array_equal(z["hits"], data) and np.array_equal(z["names"], names))
    write(
        head + "record",
        [dict(sha=digest(f), bytes=f.stat().st_size, questions=len(data) * 30, views=data.size)],
    )
    if split == "val":
        choice = select(data.sum((0, 1)), names)
        write("gardenia_choice", [choice])
        print(choice)
    print(split, "verified", data.size, sum(r["distinct"] for r in output[-2]))


if __name__ == "__main__":
    main(sys.argv[1])
