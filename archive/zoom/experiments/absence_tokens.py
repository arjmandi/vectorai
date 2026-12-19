"""Fixed-width token records; use labels during preparation only for fitting and checks."""

import sys
from array import array
from collections import Counter
from time import perf_counter

import numpy as np

from src.absence import HOME
from src.absence_field import locate
from src.fact_codec import RELATIONS, encode

from .absence_data import entries
from .common import write


def where(mode, group, kind):
    return HOME / f"{mode}-{group}-{kind}.npz"


def vector(item, kind):
    q = item.request()
    if kind == "closed":
        return encode(q.title, (q.sentence,)), RELATIONS.index(item.relation)
    if kind == "joint":
        return encode(q.question, (q.sentence,)), 0
    if kind == "base":
        return encode(q.title, (q.sentence,)), 0
    raise ValueError(kind)


def prepare(mode, group, kind):
    if (mode == "closed") != (kind == "closed"):
        raise ValueError("Check input contract")
    start = perf_counter()
    ptr = [0]
    roles = array("i")
    ids = array("H")
    shape = array("B")
    left = array("i")
    right = array("i")
    marks = array("B")
    usable = []
    checked = group in ("fit", "check")
    totals = Counter(n=0, beyond=0, source_empty=0, maxlength=0)
    for i, item in enumerate(entries(mode, group)):
        c, r = vector(item, kind)
        n = len(c.ids)
        ptr.append(ptr[-1] + n)
        roles.append(r)
        ids.frombytes(c.ids.tobytes())
        shape.frombytes(c.shape.tobytes())
        left.frombytes(c.left.tobytes())
        right.frombytes(c.right.tobytes())
        totals["n"] += 1
        totals["source_empty"] += int(c.right.max() == 0)
        totals["beyond"] += int(c.right.max() < len(item.text.rstrip()))
        totals["maxlength"] = max(totals["maxlength"], n)
        mark = np.zeros((n, 2), "B")
        if checked:
            positions = locate(item.text, item.answers, c.left, c.right)
            if positions is not None:
                for a, b in positions:
                    mark[a, 0] = 1
                    mark[b, 1] = 1
            usable.append(positions is not None)
        else:
            usable.append(False)
        marks.frombytes(mark.tobytes())
        if (i + 1) % 50000 == 0:
            print(mode, group, kind, i + 1, round(perf_counter() - start, 3), flush=True)
    file = where(mode, group, kind)
    np.savez_compressed(
        file,
        ptr=np.array(ptr, "i"),
        role=np.asarray(roles),
        ids=np.asarray(ids),
        shape=np.asarray(shape),
        left=np.asarray(left),
        right=np.asarray(right),
        usable=np.array(usable),
        mark=np.asarray(marks).reshape((-1, 2)).astype(bool),
    )
    result = dict(
        mode=mode,
        split=group,
        kind=kind,
        **totals,
        fit=int(checked),
        usable=sum(usable),
        tokens=ptr[-1],
        stored=file.stat().st_size,
        seconds=perf_counter() - start,
    )
    write(f"absence_{mode}_{group}_{kind}_build", [result])
    print(result, flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        for group in (
            ("fit", "check", "select", "test")
            if job == "closed"
            else ("fit", "check", "dev", "test")
        ):
            prepare(job, group, sys.argv[1])
