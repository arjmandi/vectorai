"""Verify the top-k certificates without any question labels."""

import sys
import time

import torch

from src.book_roots import (
    BOOKS,
    check,
    dest,
    emit,
    encoded,
    on_disk,
    original,
    read,
    seals,
    sha,
    stamp,
    unpack,
)
from src.book_roots_check import certificate

from .book_roots_direct import CODE, STAGE


def run(act):
    check(act in ("export", "verify"))
    seals(*CODE, "BOOK-ROOTS-CHECK-PLAN", "BOOK-ROOTS-CHECK-CODE")
    torch.set_num_threads(1)
    (mem,) = original("memory")
    proofs = {}
    timings = []
    for b in BOOKS if act == "export" else reversed(BOOKS):
        export = on_disk(STAGE + "_export", b)
        verify = on_disk(STAGE + "_verify", b)
        check(
            export["direct_files"] == verify["direct_files"]
            and export["screen"] == verify["screen"]
        )
        p = dest(STAGE, b)
        check(export["direct_files"][0]["digest"] == sha(p))
        d = encoded(b, ("ask", "graph"))
        item = unpack(d["graph"], mem, 1)
        x, y = item.params(d["ask"]["hidden"])
        check(
            stamp(dict(x=x))
            == next(r["score_sha"] for r in export["shifts"] if r["name"] == "cosine")
        )
        z = read(p)
        ids = z["orders"][list(z["labels"]).index("analytic_limit")]
        for k, r in zip((3, 32), export["screen"], strict=True):
            check(r["k"] == k and r["ordered_hash"] == stamp(dict(ids=ids[:, :k].astype("i8"))))
            t0 = time.perf_counter()
            cert = certificate(y[:, :, 0], item.edges, ids[:, :k])
            timings.append(dict(book=b, k=k, seconds=time.perf_counter() - t0))
            proofs[b, k] = dict(book=b, k=k, n=len(ids), **cert)
            print(act, b, k, cert["boundary_equal"], cert["minimum_slack"], flush=True)
    emit("certified", [proofs[i] for i in sorted(proofs)], act)
    if act == "export":
        emit("certified_times", timings, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
