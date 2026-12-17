"""Grade only committed displays. Every distinct screen is checked as an actual quotation."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import WIDTHS, check, nested
from src.guten_subject import lost
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels, matching, verify_window
from .guten_show import read


def review(shelf, marks, task, starts):
    check(len(marks) == len(starts) == len(task.spans) and shelf.n == task.n)
    hits = task.score(starts)
    yes = np.zeros_like(hits)
    origin = np.zeros_like(hits)
    where = np.asarray([m.original for m in marks])
    source = 0
    no_whitespace = 0
    absent = 0
    locations = []
    physical = 0
    for i, mark in enumerate(marks):
        known = matching(shelf.chunks, mark)
        a = mark.original
        source += int(a in known)
        absent += int(not known)
        if 0 <= a < len(shelf.chunks):
            # Report a diagnostic for data quality. Never change the actual task.
            no_whitespace += int(
                bool(
                    mark.target
                    and " ".join(mark.target.split()) in " ".join(shelf.chunks[a].lower().split())
                )
            )
            origin[i] = (starts[i] < shelf.ptr[a + 1]) & (starts[i] + WIDTHS > shelf.ptr[a])
        for h, w in enumerate(WIDTHS):
            choices, j = np.unique(starts[i, :, h], return_inverse=True)
            test = np.array(
                [verify_window(shelf, v, v + w, mark, task.spans[i]) for v in choices], bool
            )
            yes[i, :, h] = test[j]
            physical += len(test)
        locations.append(len(task.spans[i]))
    check(np.array_equal(yes, hits))
    check((hits <= task.fits()[:, None, :]).all())
    consistent = nested(starts, shelf.n)
    check(np.array_equal(consistent, np.all(lost(starts) == 0, axis=2)))
    check((np.diff(hits[consistent].astype(int), axis=-1) >= 0).all())
    widths = task.width()
    valid = (where >= 0) & (where < len(shelf.chunks))
    out = dict(
        questions=len(marks),
        widths=hits.size,
        unique=physical,
        source=source,
        empty=sum(not m.target for m in marks),
        absent=absent,
        normalized=no_whitespace,
        missing=int((widths > shelf.n).sum()),
        multiple=int((np.array(locations) > 1).sum()),
        original=int(valid.sum()),
        short=int((widths <= 48).sum()),
        mid=int((widths <= 112).sum()),
        long=int((widths <= 224).sum()),
    )
    arrays = dict(
        hits=hits,
        origin=origin,
        length=np.where(widths > shelf.n, -1, widths).astype("i4"),
        found=np.asarray(locations, "i4"),
    )
    return arrays, out


def path(split):
    check(split in ("val", "test"))
    return OUT / f"guten-{split}-hits.npz"


def grade(split):
    check_seals("GUTEN-GRADE-CODE", "GUTEN-SUBJECT", "GUTEN-MATCH")
    views = read(split)
    file = path(split)
    name = "guten_" + split + "_screens"
    check(not file.exists() and not (RESULTS / (name + ".csv")).exists())
    group = labels(split)
    rows = []
    arrays = []
    for m in catalog(split):
        t = clock()
        k = m["book"]
        shelf, marks, task = targets(m, group)
        x = views[k]
        scores, info = review(shelf, marks, task, x.starts)
        rows.append(dict(book=k, **info, elapsed=clock() - t))
        arrays.append(scores)
        print(
            split,
            k,
            len(rows),
            info["widths"],
            info["unique"],
            round(rows[-1]["elapsed"], 3),
            flush=True,
        )
    storage = {key: np.stack([b[key] for b in arrays]) for key in arrays[0]}
    with file.open("xb") as f:
        np.savez_compressed(f, **storage)
    with np.load(file) as h:
        check(
            set(storage) == set(h.files)
            and all(np.array_equal(h[k], v) for k, v in storage.items())
        )
    write(name, rows)
    print("verified", split, len(rows), file.stat().st_size, digest(file))


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    grade(sys.argv[1])
