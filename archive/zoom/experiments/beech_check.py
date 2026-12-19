"""Independent normalization, allocated mass and original-address checks."""

import sys
import time

import numpy as np

from src.beech import STEPS, STRATEGIES, compile_block, prepare, run
from src.plum import BITS, READERS, menu, probabilities, tickets
from src.plum_time import audit
from src.rowan import check
from src.velocity_store import check_seals

from .common import tokens, write
from .plum_time import inputs


def blocks(work, docs, stage):
    counts = []

    def inspect(page, book, k, recipe, words):
        pos = work.span[slice(*work.ptr[page : page + 2])]
        first, last = menu(len(pos))
        stream = book.display(k)
        full = np.full_like(stream, -1)
        lookup = {w: i for i, w in enumerate(words)}
        text = docs[page]
        check(len(stream) == len(first))
        for t, (a, b) in enumerate(zip(pos[first, 0].tolist(), pos[last, 1].tolist(), strict=True)):
            y = tokens(text[a:b])
            full[t, : len(y)] = [lookup[s] for s in y]
        check(np.array_equal(stream, full))
        counts.append(
            dict(
                stage=stage,
                page=int(page),
                terms=len(words),
                positions=len(pos),
                intervals=len(first),
                slices=len(recipe[-1]),
                blocks=int(recipe[0][-1, 0]) + 1,
                distinct=len(recipe[3]) - 1,
                bytes=sum(x.nbytes for x in recipe),
                normalized=int((full >= 0).sum()),
            )
        )
        if len(counts) % 400 == 0:
            print("verified blocks", len(counts), flush=True)

    lib = prepare(work, docs, tokens, None if stage == "check" else np.unique(work.pages), inspect)
    check(lib[0].bytes() == sum(r["bytes"] for r in counts))
    return counts, lib


def masses(book, work, temps, depth):
    y = work.scores
    v = y.reshape(-1, y.shape[2], 2)
    a, b = menu(y.shape[2])
    different, total, nonzero, retained, shift = [
        np.zeros(len(READERS), np.int64) for _ in range(5)
    ]
    for i in range(0, len(v), 25):
        x = v[i : i + 25]
        n = len(x) // len(READERS)
        z = x[:, a, 0] + x[:, b, 1]
        _, c = probabilities(z, np.tile(temps, n))
        w = tickets(c, depth)
        got = book.masses(x, temps, depth)
        q = got[:, a, b - a].astype(np.int64)
        check(np.all(q.sum(1) == (1 << depth)) and np.all(got.sum((1, 2)) == (1 << depth)))

        def count(u, rows=n):
            return u.reshape(rows, len(READERS), -1).sum((0, 2))

        different += count(q != w)
        shift += count(np.abs(q - w))
        total += count(np.isfinite(z))
        nonzero += count(w > 0)
        retained += count(q > 0)
        check((q[~np.isfinite(z)] == 0).all())
    return [
        dict(
            reader=k,
            depth=depth,
            legal=int(total[i]),
            positive=int(nonzero[i]),
            native_positive=int(retained[i]),
            differences=int(different[i]),
            l1=int(shift[i]),
        )
        for i, k in enumerate(READERS)
    ]


def decisions(stage, lib, work, temps, reference, depth):
    n = len(work.pages)
    out = []
    last = None
    for m, method in enumerate(STRATEGIES):
        y = run(lib, work, temps["word"], method, depth)
        target, _ = audit(reference, temps, "word" if m else "endpoint", n, depth)
        same = (target == y[:, :, :2]).all(2)
        check((y[:, :, 3] > 0).all() and (y[:, :, 2] < len(STEPS)).all())
        if m:
            if last is not None:
                check(((last == 0) | (y[:, :, 2] == last) | (last == 6)).all())
            last = y[:, :, 2]
        for j, r in enumerate(READERS):
            z = y[:, j]
            out.append(
                dict(
                    stage=stage,
                    depth=depth,
                    method=method,
                    reader=r,
                    n=n,
                    identical=int(same[:, j].sum()),
                    loads=int(z[:, 7].sum()),
                    actions=int(z[:, 10].sum()),
                    eligible=int(z[:, 3].sum()),
                    **{name: int((z[:, 2] == j).sum()) for j, name in enumerate(STEPS)},
                )
            )
    return out


def checks(stage):
    check(stage in ("pilot", "check"))
    check_seals(
        "BEECH-PLAN",
        "BEECH-CORE",
        "BEECH-CODE",
        "PLUM-CORE",
        "PLUM-CHOICE",
        "PLUM-TIME-CODE",
        "PLUM-" + stage.upper(),
        "LIME-CORE",
    )
    if stage == "check":
        check_seals("BEECH-PILOT")
    start = time.monotonic()
    work, docs, reference, temps = inputs(stage)
    entries, lib = blocks(work, docs, stage)
    print(
        "Index",
        len(entries),
        lib[0].bytes(),
        lib[0].retained(),
        round(time.monotonic() - start, 3),
        flush=True,
    )
    paid = []
    answers = []
    for depth in BITS:
        rows = masses(lib[0], work, temps["word"], depth)
        paid.extend(dict(stage=stage, **r) for r in rows)
        result = decisions(stage, lib, work, temps, reference, depth)
        answers.extend(result)
        print(
            depth,
            sum(r["differences"] for r in rows),
            sum(r["n"] - r["identical"] for r in result),
            round(time.monotonic() - start, 3),
            flush=True,
        )
    for name, panel in (("blocks", entries), ("weights", paid), ("decisions", answers)):
        write("beech_" + stage + "_" + name, panel)


def scale():
    data = []
    for n in (1, 8, 16, 30, 60, 120, 240, 384):
        for style in ("separate", "grouped", "unbroken"):
            text = ""
            points = []
            for i in range(n):
                if i and (style == "separate" or (style == "grouped" and i % 3 == 0)):
                    text += " "
                points.append((len(text), len(text) + 1))
                text += chr(0x4E00 + i)
            arrays, terms = compile_block(text, np.array(points), tokens)
            data.append(
                dict(
                    n=n,
                    style=style,
                    intervals=len(menu(n)[0]),
                    slices=len(arrays[-1]),
                    terms=len(terms),
                    bytes=sum(x.nbytes for x in arrays),
                )
            )
    write("beech_scale", data)


if __name__ == "__main__":
    checks(sys.argv[1])
    if sys.argv[1] == "pilot":
        scale()
