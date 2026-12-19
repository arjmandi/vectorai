"""Grade only saved views, recovering each distinct physical screen."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.sparse_rank import METHODS
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import review
from .guten_marks import labels
from .sparse_views import audit, place
from .veto_views import arrays, save


def path(split):
    check(split in ("val", "test"))
    return OUT / ("sparse-" + split + "-hits.npz")


def views(split):
    check_seals("SPARSE-" + split.upper() + "-VIEWS", "SPARSE-VIEWS-CODE")
    data = arrays(place(split))
    order = catalog(split)
    check(
        tuple(data.pop("modes")) == METHODS
        and data.pop("book").tolist() == [int(m["book"]) for m in order]
    )
    for i, m in enumerate(order):
        audit({k: v[i] for k, v in data.items()}, int(m["words"]))
    return data


def main(split):
    check_seals("SPARSE-GRADE-CODE", "GUTEN-GRADE-CODE", "GUTEN-SUBJECT", "GUTEN-MATCH")
    if split == "test":
        check_seals("SPARSE-CHOICE")
    data = views(split)
    name = "sparse_" + split + "_screens"
    check(not path(split).exists() and not (RESULTS / (name + ".csv")).exists())
    answers = labels(split)
    hit = []
    original = []
    logs = []
    for i, m in enumerate(catalog(split)):
        shelf, marks, task = targets(m, answers)
        x = data["starts"][i]
        starts = x.transpose(1, 0, 2, 3).reshape(len(marks), -1, x.shape[-1])
        z, bill = review(shelf, marks, task, starts)
        logs.append(dict(book=m["book"], **bill))
        for k, r in (("hits", hit), ("origin", original)):
            y = z[k].reshape(len(marks), len(METHODS), 33, 3).transpose(1, 0, 2, 3)
            check(y.shape == x.shape)
            r.append(y)
        print(i + 1, m["book"], bill["unique"], flush=True)
    save(False, path(split), dict(hits=np.stack(hit), original=np.stack(original)))
    write(name, logs)
    print("verified", split, sum(r["widths"] for r in logs), sum(r["unique"] for r in logs))


if __name__ == "__main__":
    check(sys.argv[1:] in (["val"], ["test"]))
    main(sys.argv[1])
