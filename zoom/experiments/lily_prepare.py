"""Rebuild already paid prefixes. Never export question strings, answer strings or prompts."""

import sys
from collections import Counter
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, key
from src.lily import occurrences, value
from src.lily_words import STEPS, Seen, groups, stats
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import tokens, write
from .damage_inputs import records, reference, response, verify
from .jury_choose import sequence
from .jury_fit import data_for
from .jury_inputs import STOP, indices, observed
from .turn_inputs import answers
from .volume_data import full

HOME = CACHE / "lily"
DIMS = dict(found=(1366, 2, 30788, 6830), given=(464, 60, 399125, 89088))
STORES = (
    "x",
    "membership",
    "choice",
    "mask",
    "question",
    "weight",
    "n",
    "prefix",
    "ids",
    "address",
    "times",
    "polarity",
    "empty",
    "lengths",
    "hit",
    "ref",
)


def check(x):
    if not x:
        raise ValueError("Check prefix and panel consistency")


def path(panel, k):
    return HOME / (panel + "-" + k + ".npy")


def read(panel, columns=STORES):
    check_seals("LILY-ARRAYS-" + panel.upper(), "LILY-PREP-CODE")
    log = {x["array"]: x for x in records("lily_" + panel + "_inputs")}
    check(set(log) == set(STORES))
    out = {}
    for k in columns:
        r = log[k]
        f = path(panel, k)
        check(r["panel"] == panel and digest(f) == r["sha"])
        y = np.load(f, mmap_mode="r")
        check(r["shape"] == "x".join(map(str, y.shape)) and str(y.dtype) == r["dtype"])
        out[k] = y
    return out


def open_tables(panel):
    n, g, u, t = DIMS[panel]
    h = n * g
    size = len(indices(panel)[0])
    dims = dict(
        x=("f", (u, 145)),
        membership=("?", (u, STEPS)),
        choice=("f", (t, 481)),
        mask=("i", h),
        question=("i", h),
        weight=("d", h),
        n=("i", h),
        prefix=("i", (h, STEPS)),
        ids=("i", n),
        address=("i", t),
        times=("d", (n, size)),
        polarity=("?", (n, size)),
        empty=("?", (n, size)),
        lengths=("i", (n, size)),
        hit=("?", u),
        ref=("i", n),
    )
    check(list(dims) == list(STORES))
    return {
        k: np.lib.format.open_memmap(path(panel, k), "w+", a, (b,) if isinstance(b, int) else b)
        for k, (a, b) in dims.items()
    }


def main(panel):
    start = clock()
    check_seals(
        "LILY-PLAN",
        "LILY-FIT",
        "LILY-MATH-CODE",
        "LILY-PREP-CODE",
        "JURY-INPUTS",
        "JURY-FITTED",
        "JURY-OBSERVED",
        "JURY-RESULTS",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    names = {int(r["book"]): r["title"] for r in records("hop_inventory")}
    data = data_for(panel)
    slots, _ = indices(panel)
    paths = groups(sequence(panel))
    mult = Counter(map(len, paths))
    seen = {}
    questions = {}
    labels = answers()
    truth = dict(reference(panel))
    out = open_tables(panel)
    timings = []
    candidate = token = h = 0
    check(len(paths) == DIMS[panel][1])
    for i, (ident, sample) in enumerate(response(panel)):
        book = ident // 100000
        check(data["ids"][i] == ident)
        if book not in questions:
            questions[book] = full(book)["questions"]
        statement = questions[book][ident % 100000]
        q = tokens(statement)
        check(seen.setdefault(key(" ".join(q)), book) == book)
        actual = tokens(labels[statement])
        valid = verify(panel, ident, sample, truth)
        check(all(value(sample[j].bag, actual) == valid[j] for j in sample))
        truth_set = set(occurrences(actual))
        views = [
            Seen(
                sample[j],
                observed(
                    statement,
                    names[book],
                    sample[j],
                    (256, 512, 1536)[j] if panel == "found" else j.bit_count(),
                    None if panel == "found" else j.bit_count(),
                ),
            )
            for j in slots
        ]
        check(np.array_equal([c.msg.seconds for c in views], data["seconds"][i]))
        check(np.array_equal(np.array([c.view.features for c in views], "f"), data["single"][i]))
        out["ids"][i] = ident
        out["ref"][i] = len(actual)
        out["times"][i] = [c.msg.seconds for c in views]
        out["polarity"][i] = [c.negative for c in views]
        out["lengths"][i] = [len(c.answer) for c in views]
        out["empty"][i] = [not c.answer for c in views]
        for order in paths:
            subset = [views[j] for j in order]
            words, x, mask, choices = stats(q, STOP, subset)
            k = len(order)
            u = len(words)
            tags = np.array([w in truth_set for w in words], bool)
            matches = tags.astype(int) @ mask[:, :k]
            for t, j in enumerate(order):
                credit = valid[slots[j]]
                check(
                    credit.numerator * max(1, len(actual) + len(views[j].answer))
                    == 2 * matches[t] * credit.denominator
                )
            out["question"][h] = i
            out["mask"][h] = u
            out["weight"][h] = 1.0 / mult[k]
            out["n"][h] = k
            out["prefix"][h] = [*order, *([-1] * (STEPS - k))]
            dest = slice(token, token + u)
            rows = slice(candidate, candidate + k)
            out["x"][dest] = x
            out["membership"][dest] = mask
            out["hit"][dest] = tags
            out["choice"][rows] = choices
            out["address"][rows] = order
            candidate += k
            token += u
            h += 1
        if not (i + 1) % 100 or i == len(data["ids"]) - 1:
            print(panel, i + 1, h, candidate, token, round(clock() - start, 2), flush=True)
    check(
        len(questions) == 19
        and (i + 1, len(paths), token, candidate) == DIMS[panel]
        and h == (i + 1) * len(paths)
    )
    check(np.array_equal(data["empty"], out["empty"]) and out["lengths"].max() <= 128)
    for k, v in out.items():
        v.flush()
        timings.append(
            dict(
                panel=panel,
                array=k,
                shape="x".join(map(str, v.shape)),
                dtype=str(v.dtype),
                bytes=path(panel, k).stat().st_size,
                sha=digest(path(panel, k)),
            )
        )
    write("lily_" + panel + "_inputs", timings)
    write(
        "lily_" + panel + "_build",
        [
            dict(
                panel=panel,
                requests=i + 1,
                works=len(questions),
                prefixes=h,
                tokens=token,
                replies=candidate,
                empty=(out["mask"] == 0).sum(),
                distinct=len(paths),
                width=out["lengths"].max(),
                seconds=clock() - start,
                bytes=sum(r["bytes"] for r in timings),
            )
        ],
    )
    print("verified", panel, len(timings))


if __name__ == "__main__":
    main(sys.argv[1])
