"""Independent check from unmodified question records, without a model or location."""

import csv
import re
import string
import sys

import numpy as np

from src.guten import check
from src.salvia import DETAIL
from src.tulip import ROOT, digest
from src.velocity_store import check_seals

from .common import write


def words(s):
    v = "".join(k for k in s.lower() if k not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", v).split()


def remove_one(a, b):
    v = list(b)
    shared = 0
    for s in a:
        if s in v:
            v.remove(s)
            shared += 1
    return 2 * shared / (len(a) + len(b)) if shared else 0.0


def calculate(ids):
    import pyarrow.parquet as pq

    from .fable_data import RAW
    from .guten_data import HASHES

    p = RAW / "questions.parquet"
    check(digest(p) == HASHES["questions"])
    rows = pq.read_table(
        p,
        columns=["Question", "Answer", "Book ID"],
        filters=[("Book ID", "in", list(map(int, ids)))],
        use_threads=False,
    ).to_pylist()
    result = []
    for i in ids:
        v = [t for t in rows if t["Book ID"] == i]
        scores = []
        nq = nr = exact = 0
        for t in v:
            q = words(t["Question"])
            r = words(t["Answer"])
            scores.append(remove_one(q, r))
            nq += len(q)
            nr += len(r)
            exact += int(bool(r) and q == r)
        check(len(scores) == 30)
        result.append(
            dict(
                book=i,
                n=len(v),
                input=nq,
                reference=nr,
                score=sum(scores),
                zero=scores.count(0.0),
                full=scores.count(1.0),
                exact=exact,
            )
        )
    return result


def main(action):
    check(action in ("export", "verify", "replay"))
    check_seals("SALVIA-COPY-CODE", "SALVIA-CORE", "SALVIA-BOOKS", "GUTEN-DATA")
    with np.load(ROOT / "results" / "salvia_books.npz") as f:
        ids = f["books"]
        a = f["counts"][:, f["names"].tolist().index(DETAIL[1]), 0]
    if action == "replay":
        check_seals("SALVIA-COPY")
    else:
        direct = calculate(ids)
        if action == "export":
            write("salvia_copy", direct)
    with (ROOT / "results" / "salvia_copy.csv").open() as f:
        rows = list(csv.DictReader(f))
    if action != "replay":
        for v, w in zip(rows, direct, strict=True):
            check(v == {k: str(t) for k, t in w.items()})
    for i, r in enumerate(rows):
        check(int(r["book"]) == ids[i] and int(r["n"]) == 30 and int(r["exact"]) == a[i, 12])
        check(
            int(r["input"]) == a[i, 15]
            and int(r["reference"]) == a[i, 16]
            and abs(a[i, 0] - float(r["score"])) < 1.0e-10
        )
    check(len(rows) == len(ids) == 60)
    print("verified", action, len(rows), a[:, 0].sum() / 18)


if __name__ == "__main__":
    main(sys.argv[1])
