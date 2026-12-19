"""Cross the two frozen fits and captures and require both old diagonals to agree."""

import numpy as np

from src.birch import BASE, METHODS
from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import Shelf, check, nested
from src.guten_clauses import inputs as geometry
from src.pool import METHODS as OLD
from src.spruce import Compiled
from src.velocity_store import check_seals

from . import birch_capture, birch_fit, birch_grade, pool_capture, pool_fit, pool_grade
from .common import write
from .guten_data import catalog, inputs
from .guten_enroll import targets
from .guten_grade import review
from .guten_marks import labels
from .guten_reveal import join
from .pool_views import stream
from .reader_replay import records
from .veto_views import arrays, save

CELLS = ("earlier", "replies", "fit", "both")
FIELDS = ("initial", "reply", "bill", "starts", "gain")
SPLITS = ("val", "test")


def file(split):
    check(split in SPLITS)
    return OUT / f"birch-cross-{split}.npz"


def diagonal(split):
    for tag, module, j in (
        ("POOL", pool_grade, OLD.index(SOURCE)),
        ("BIRCH", birch_grade, METHODS.index(BASE)),
    ):
        check_seals(f"{tag}-{split.upper()}-HITS", f"{tag}-GRADE-CODE")
        x = module.views(split)
        z = arrays(module.path(split))
        yield {k: a[:, j].copy() for k, a in (x | z).items()}


def audit(data, n):
    check(set(data) == set(FIELDS))
    for k in FIELDS:
        x = data[k]
        check(np.isfinite(x).all())
        if k in ("starts", "gain"):
            check(x.shape == (4, 30, 33, 3) and np.all(x[0, :, 0] == x[:, :, 0]))
        else:
            check(x.shape == (4, 30, 32))
    for k in ("initial", "bill"):
        check(np.all(data[k][0] == data[k]))
    check(nested(data["starts"], n).all() and (data["gain"] >= 0).all())


def check_copy(x, old, i):
    check(set(x) == set(old))
    for k, a in x.items():
        check(np.array_equal(a, old[k][i]))


def compute(m, readers, logs):
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    lib = geometry(shelf)
    captures = (
        pool_capture.load(m, logs[0][m["book"]])[1][SOURCE],
        birch_capture.load(m, logs[1][m["book"]])[1][BASE],
    )
    for key in ("ids", "left", "right", "reader_work"):
        check(np.array_equal(captures[0][key], captures[1][key]))
    data = join(
        [stream(net, lib, book.questions, cap, shelf.n)[0] for net in readers for cap in captures]
    )
    audit(data, shelf.n)
    return data


def grade(m, answers, views):
    shelf, marks, task = targets(m, answers)
    x = views["starts"]
    starts = x.transpose(1, 0, 2, 3).reshape(len(marks), -1, x.shape[-1])
    z, stats = review(shelf, marks, task, starts)
    result = {
        k: z[s].reshape(len(marks), 4, 33, 3).transpose(1, 0, 2, 3)
        for k, s in (("hits", "hits"), ("original", "origin"))
    }
    return result, stats


def main():
    check_seals(
        "BIRCH-CROSS-CODE",
        "BIRCH-CROSS-PLAN",
        "BIRCH-FIT-CODE",
        "BIRCH-FIT",
        "BIRCH-CAPTURE",
        "BIRCH-CODE",
        "POOL-CAPTURE-CODE",
        "POOL-OBSERVATIONS",
        "POOL-FIT-CODE",
        "POOL-FIT",
        "SPRUCE-CORE",
        "GUTEN-GRADE-CODE",
        "GUTEN-SUBJECT",
        "GUTEN-MATCH",
    )
    name = "birch_cross_audit"
    check(
        not (RESULTS / (name + ".csv")).exists()
        and all(not file(split).exists() for split in SPLITS)
    )
    readers = (Compiled(pool_fit.models(SOURCE)), Compiled(birch_fit.models(BASE)))
    logs = [{x["book"]: x for x in records(group + "_capture")} for group in ("pool", "birch")]
    rows = []
    for split in SPLITS:
        books = catalog(split)
        old, new = diagonal(split)
        views = [compute(m, readers, logs) for m in books]
        answers = labels(split)
        off = []
        for i, (m, v) in enumerate(zip(books, views, strict=True)):
            y, stats = grade(m, answers, v)
            v.update(y)
            for index, ref in ((0, old), (3, new)):
                check_copy({k: a[index] for k, a in v.items()}, ref, i)
            off.append({k: a[1:3] for k, a in v.items()})
            rows.append(dict(split=split, book=m["book"], **stats, diagonals=2))
            print(split, i + 1, m["book"], stats["unique"], flush=True)
        save(
            False,
            file(split),
            join(off) | dict(book=np.array([int(m["book"]) for m in books], "i4")),
        )
    write(name, rows)


if __name__ == "__main__":
    main()
