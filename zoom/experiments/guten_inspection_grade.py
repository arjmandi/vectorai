"""Grade the exact same marked words for all precommitted inspection decisions."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_acquire import EXACT, MENU, ORDERS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_grade import path as original
from .guten_grade import review
from .guten_marks import labels
from .guten_reveal import open_run, read
from .reader_replay import records


def path(split):
    check(split in ("val", "test"))
    return OUT / f"guten-{split}-inspection-hits.npz"


def grade(split):
    chosen = open_run(split)
    v = read(split)
    check_seals("GUTEN-" + split.upper() + "-GRADES", "GUTEN-INSPECTION-GRADE", "GUTEN-GRADE-CODE")
    file = path(split)
    table = "guten_" + split + "_inspection_screens"
    check(not file.exists() and not (RESULTS / (table + ".csv")).exists())
    with np.load(original(split)) as f:
        size = f["length"]
        counts = f["found"]
    groups = labels(split)
    rows = []
    h = []
    for j, (m, c, x) in enumerate(
        zip(catalog(split), records("guten_" + split + "_screens"), v["starts"], strict=True)
    ):
        t = clock()
        shelf, marks, task = targets(m, groups)
        scores, info = review(shelf, marks, task, x)
        check(
            m["book"] == c["book"]
            and all(c[k] == str(a) for k, a in info.items() if k not in ("widths", "unique"))
        )
        check(
            np.array_equal(scores["length"], size[j]) and np.array_equal(scores["found"], counts[j])
        )
        y = scores["hits"]
        check(np.array_equal(y[:, : len(EXACT) : 2], y[:, 1 : len(EXACT) : 2]))
        if chosen is not None:
            for k in ORDERS:
                check(
                    np.array_equal(y[:, MENU.index(k + "32")], y[:, MENU.index("choose_" + chosen)])
                )
        h.append(y)
        rows.append(dict(book=m["book"], **info, elapsed=clock() - t))
        print(split, m["book"], j + 1, info["unique"], flush=True)
    hits = np.stack(h)
    with file.open("xb") as stream:
        np.savez_compressed(stream, hits=hits)
    with np.load(file) as saved:
        check(np.array_equal(hits, saved["hits"]))
    write(table, rows)
    print(split, len(h), digest(file), file.stat().st_size)


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    grade(sys.argv[1])
