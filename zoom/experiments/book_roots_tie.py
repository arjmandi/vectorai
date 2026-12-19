"""Recheck one alternate BLAS reduction on book 33. Preserve every original edge."""

import sys

import numpy as np
import torch

from src.book_roots import (
    BASE,
    SPANS,
    census,
    check,
    dest,
    emit,
    encoded,
    mini_meta,
    on_disk,
    original,
    publish,
    receipt,
    seals,
    sha,
    unpack,
)

from .book_roots_write import THREADS, level_links, one, write_rules

TITLE = 33


def exact_witness(z, i, a, b):
    """Integer comparison of direction cosines before division by 48."""
    q = np.empty((len(z.code), z.code.shape[1] * 2), "i8")
    q[:, ::2] = z.code & 15
    q[:, 1::2] = z.code >> 4
    q -= 7
    check((np.abs(q) <= 7).all())
    sq = (q * q).sum(1)
    dot = q @ q[i]
    check(sq.min() > 0 and dot[a] > 0 and sq.max() <= 384 * 49)
    score = dot * abs(dot)
    eligible = np.arange(len(q)) != i
    flag = score * sq[a] - score[a] * sq
    check(flag[eligible].max() == 0)
    check(np.array_equal(np.flatnonzero((flag == 0) & eligible), sorted([a, b])))
    return dict(
        book=TITLE,
        span=64,
        row=i,
        writer=int(a),
        alternate=int(b),
        norm=int(sq[i]),
        norm_writer=int(sq[a]),
        norm_alternate=int(sq[b]),
        dot_writer=int(dot[a]),
        dot_alternate=int(dot[b]),
    )


def verify(mem):
    d = encoded(TITLE, ("graph",))["graph"]
    rows = []
    for span in SPANS:
        z = unpack(d, mem, span)
        c = mem.unit(mem.coefficients(z.code))
        alt = level_links(c)
        actual = z.edges
        if span != 64:
            check(np.array_equal(alt, actual))
            continue
        check(len(c) == 113 and np.array_equal(actual[:, :3], alt[:, :3]))
        i = 5
        a, b = int(actual[i, 3]), int(alt[i, 3])
        check((a, b) == (19, 18) and np.array_equal(np.flatnonzero(actual[:, 3] != alt[:, 3]), [i]))
        first, second = c @ c.T, c[np.arange(len(c))] @ c.T
        check(first[i, a] > first[i, b] and second[i, a] < second[i, b])
        rows.append(
            dict(
                **exact_witness(z, i, a, b),
                writer_a=float(first[i, a]),
                writer_b=float(first[i, b]),
                alt_a=float(second[i, a]),
                alt_b=float(second[i, b]),
            )
        )
    check(len(rows) == 1)
    return rows[0]


def run(mode):
    seals(*BASE, "BOOK-ROOTS-TIE-CODE")
    torch.set_num_threads(THREADS)
    p, mem = original("encoder", "memory")
    if mode == "verify":
        mini_meta()
        ref = census()[TITLE]
        write_rules()
        # With all files pinned *and present* this mode performs read-only equality
        # checks in save(). Verify the independent reduction separately above.
        old = on_disk("write", TITLE)["record"]
        for stage in ("raw", "ask", "graph"):
            check(sha(dest(stage, TITLE)) == old[stage + "_sha"])
        result = one(TITLE, ref, p.Encoder(), mem, "export")
        check(result["record"] == old)
        validation = verify(mem)
        publish(receipt("tie", TITLE), validation)
        f = receipt("check", TITLE)
        if not f.exists():
            publish(f, result)
        check(on_disk("check", TITLE)["record"] == old)
        print("verified", TITLE, validation)
    else:
        check(mode in ("merge", "check"))
        parsed = verify(mem)
        check(parsed == on_disk("tie", TITLE))
        emit("tie", [parsed], "export" if mode == "merge" else "verify")
        print(mode, parsed)


if __name__ == "__main__":
    run(*sys.argv[1:])
