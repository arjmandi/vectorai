"""Read all anonymous questions and every block and paragraph with the verified CLS model."""

import sys
from time import perf_counter as clock

import numpy as np

from src.novel_bge import CHANNELS, DIM, LEVELS, STORAGE, comparisons, margins, verified_files
from src.novel_control_data import TEST, batches, check, sha, stamp, tokenizer
from src.velocity_store import check_seals

from .novel_bge_check import model
from .novel_control_inputs import by_book, emit, rows, save, source


def forward(net, items):
    mat = np.full((len(items), DIM), np.nan, dtype="f")
    used = np.zeros(len(items), dtype=bool)
    real = padded = n = 0
    start = clock()
    for ix, x, mask in batches(items, 12, 8):
        out = net.predict(x, visible=mask)
        check(out.shape == (len(ix), DIM) and not used[ix].any())
        mat[ix] = out
        used[ix] = True
        real += int(mask.sum())
        padded += mask.size
        n += 1
        if n % 320 == 0:
            print("batch", n, int(used.sum()), len(items), round(clock() - start, 3), flush=True)
    check(used.all() and real == sum(map(len, items)) and np.isfinite(mat).all())
    return (
        mat,
        dict(rows=len(items), batches=n, tokens=real, padded=padded, vector=stamp({"x": mat})),
        clock() - start,
    )


def file(b):
    check(b in TEST)
    return STORAGE / f"scores-{b}.npz"


def reopened(b):
    tag = by_book("novel_controls_bge_verified", b)
    path = file(b)
    check(tag["sha"] == sha(path))
    with np.load(path, allow_pickle=False) as z:
        a = dict(z)
    check(stamp(a) == tag["scores"])
    return {
        kind: {k.removeprefix(kind + "_"): v for k, v in a.items() if k.startswith(kind + "_")}
        for kind in CHANNELS
    }


def one(doc, net, level, act):
    b = doc.book
    work = []
    ties = []
    price = []
    output = {}
    for kind in ("questions", *CHANNELS):
        row = dict(book=b, kind=kind, level=level)
        items = doc.rows(kind)
        d, usage, elapsed = forward(net, items)
        work.append(dict(**row, **usage))
        t = clock()
        if kind == "questions":
            q = d
        else:
            check(usage["tokens"] - 2 * len(items) == len(doc.tokens))
            result = comparisons(q, d, doc.ptr if kind == "paragraphs" else None)
            for k, x in result.items():
                ties.append(dict(**row, method=k, **margins(x)))
                output[kind + "_" + k] = x
        duration = clock() - t
        price.append(dict(**row, encode=elapsed, dot_and_check=duration))
        print(
            act,
            b,
            kind,
            usage["rows"],
            usage["tokens"],
            round(elapsed, 3),
            round(duration, 3),
            flush=True,
        )
    save(file(b), output, act)
    return (
        work,
        ties,
        price,
        dict(book=b, level=level, layout=doc.digest, sha=sha(file(b)), scores=stamp(output)),
    )


def run(act, level, first, last):
    check(act in ("export", "verify", "pilot") and level in LEVELS)
    first, last = int(first), int(last)
    check(first in TEST and last in TEST and first <= last)
    check_seals(
        "NOVEL-BGE-PLAN",
        "NOVEL-BGE-CHECK",
        "NOVEL-BGE-REFERENCE",
        "NOVEL-BGE-NUMERICS",
        "NOVEL-BGE-READ",
        "NOVEL-CONTROLS-INPUTS",
    )
    verified_files()
    check(all(int(t["passed"]) == 1 for t in rows("novel_controls_bge_" + level)))
    if act != "pilot":
        check_seals("NOVEL-BGE-CHOICE")
    codec = tokenizer()
    net = model(level)
    for book in range(first, last + 1):
        doc = source(book, codec)
        if act == "pilot":
            for k in ("questions", *CHANNELS):
                items = doc.rows(k)
                idx = np.linspace(0, len(items) - 1, min(len(items), 120), dtype=int)
                a, usage, time = forward(net, [items[i] for i in idx])
                print(act, k, usage["tokens"], usage["padded"], time, stamp(dict(a=a)), flush=True)
            return
        work, ties, price, ver = one(doc, net, level, act)
        for key, data in (("encoded", work), ("cut", ties), ("receipt", [ver])):
            emit(f"bge_{key}_{book}", data, act)
        emit(f"bge_seconds_{act}_{book}", price, "export")


def merge(act, level):
    check(level in LEVELS and act in ("export", "verify"))
    ready = []
    for b in TEST:
        (v,) = rows(f"novel_controls_bge_receipt_{b}")
        check(v["level"] == level and v["sha"] == sha(file(b)) and int(v["book"]) == b)
        ready.append(v)
        for tag in ("encoded", "cut", "seconds_export", "seconds_verify"):
            data = rows(f"novel_controls_bge_{tag}_{b}")
            check(
                len(data) == (8 if tag == "cut" else 3)
                and all(t["book"] == str(b) and t["level"] == level for t in data)
            )
    emit("bge_verified", ready, act)
    print("verified", len(ready), level)


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
