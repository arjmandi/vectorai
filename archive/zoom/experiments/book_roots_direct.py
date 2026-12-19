"""Score common shifts and an exact short list without annotations. Seal before grading."""

import json
import sys

import numpy as np

from src.book_roots import (
    BOOKS,
    CACHE,
    OLD,
    OUT,
    check,
    dest,
    emit,
    encoded,
    folder,
    guard,
    on_disk,
    original,
    publish,
    read,
    receipt,
    rows,
    save,
    seals,
    sha,
    stamp,
    unpack,
)
from src.book_roots_direct import ORIGINAL, W, alternatives
from src.book_roots_read import FIXED, Record
from src.native import extension

from .book_roots_read import READ_SEALS

CODE = (
    *READ_SEALS,
    "BOOK-ROOTS-TIE-CODE",
    "BOOK-ROOTS-TIE-WITNESS",
    "BOOK-ROOTS-DIRECT-PLAN",
    "BOOK-ROOTS-DIRECT-CODE",
)
TIE = 33
STAGE = "direct"


def pack64(d, q, field, mem, model, flip):
    a = unpack(d, mem, 64)
    k = a.edges.copy()
    check(k[5, 3] == 19)
    if flip:
        k[5, 3] = 18
    use = mem.Level(a.code, k, a.anchors, a.first, a.end, a.chapter)
    s, bias = use.params(q)
    out = Record(TIE, d["words"], len(q), tuple(x + "_s64" for x in FIXED))
    for name, x in zip(
        FIXED,
        (
            s,
            bias @ field.WEIGHTS,
            field.exact_root(bias, 1),
            field.exact_root(bias),
            field.neural_root(model, bias),
        ),
        strict=True,
    ):
        out.add(name + "_s64", x, a.anchors, 0)
    return out.pack(), {v["method"]: v["score_sha"] for v in out.summary}


def score(b, field, mem, model, mode):
    d = encoded(b, ("graph", "ask"))
    q = d["ask"]["hidden"]
    a = unpack(d["graph"], mem, 1)
    check(np.array_equal(W, field.WEIGHTS))
    s, bias = a.params(q)
    z, checks, proof, timings = alternatives(b, s, bias, a.edges)
    p = dest(STAGE, b)
    save(p, z, mode)
    paths = [dict(book=b, kind=STAGE, digest=sha(p), values=stamp(z))]
    ties = []
    if b == TIE:
        for flip in (False, True):
            tag = "change" if flip else "keep"
            panel, scores = pack64(d["graph"], q, field, mem, model, flip)
            p = dest(STAGE + "_" + tag, b)
            save(p, panel, mode)
            paths.append(dict(book=b, kind=STAGE + "_" + tag, digest=sha(p), values=stamp(panel)))
            ties.extend(
                dict(book=b, method=method, action=tag, score_sha=val)
                for method, val in scores.items()
            )
    obj = dict(
        shifts=checks, screen=proof, direct_times=timings, direct_files=paths, tie_scores=ties
    )
    serial = json.loads(json.dumps(obj, default=lambda t: t.item(), allow_nan=False))
    if mode == "verify":
        prior = on_disk(STAGE + "_export", b)
        for k in obj:
            if k != "direct_times":
                check(serial[k] == prior[k], b, k)
    publish(receipt(STAGE + "_" + mode, b), serial)
    print(mode, b, stamp(z)[:12], flush=True)


def merge(mode):
    records = [on_disk(STAGE + "_export", b) for b in BOOKS]
    checks = [on_disk(STAGE + "_verify", b) for b in BOOKS]
    archive = {(int(r["book"]), r["method"]): r["score_sha"] for r in rows("book_roots_trace")}
    for item in records:
        for r in item["shifts"]:
            if r["name"] in ORIGINAL:
                check(r["score_sha"] == archive[r["book"], r["name"]])
        for r in item["tie_scores"]:
            if r["action"] == "keep":
                check(r["score_sha"] == archive[TIE, r["method"]])
        for r in item["direct_files"]:
            p = dest(r["kind"], r["book"])
            check(sha(p) == r["digest"] and stamp(read(p)) == r["values"])
    for k in records[0]:
        base = [v for a in records for v in a[k]]
        if k != "direct_times":
            check(base == [v for a in checks for v in a[k]])
        emit(k, base, mode)
    print("merged", mode, len(records), flush=True)


def run(mode, *args):
    seals(*CODE)
    if mode == "merge":
        seals("BOOK-ROOTS-WRITE", "BOOK-ROOTS-SCORED")
        return merge(*args)
    import torch

    torch.set_num_threads(1)
    check(mode in ("export", "verify"))
    field, mem = original("field", "memory")
    model = field.load()
    extension("novel_control")
    guard(
        [CACHE, OLD / "tmp", OUT],
        [
            folder(k)
            for k in ("receipts", "graph", "ask", STAGE, STAGE + "_change", STAGE + "_keep")
        ],
    )
    for b in BOOKS if mode == "export" else reversed(BOOKS):
        if receipt(STAGE + "_" + mode, b).exists():
            for record in on_disk(STAGE + "_" + mode, b)["direct_files"]:
                check(record["book"] == b and sha(dest(record["kind"], b)) == record["digest"])
        else:
            score(b, field, mem, model, mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
