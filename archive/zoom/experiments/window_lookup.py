"""Benchmark exact responses on identical shuffled range requests. All input IDs are shared."""

import resource
import sys
import time

import numpy as np
from rapidfuzz.distance import LCSseq

from src.native import extension
from src.window_flow import Postings, engine

from .common import write
from .window_books import NATURAL, SCALE, batches, inputs

SIZES = (1, 100, 1000, 10000, 16384)
METHODS = (
    "ondemand",
    "dense",
    "sparse",
    "wave",
    "snapshot1",
    "snapshot16",
    "snapshot64",
    "snapshot256",
)
CLOCK = time.perf_counter_ns


def fixtures(book):
    t = CLOCK()
    shared = Postings(book.text)
    u = CLOCK()
    alphabet = extension("window_direct").Source(book.text)
    end = CLOCK()
    base = dict(
        book=book.id,
        n=len(book.text),
        vocabulary=book.vocab,
        docs=len(book.boundaries) - 1,
        prompts=len(book.queries),
        load_s=book.load,
        normalized_s=book.words,
        source_bytes=book.text.nbytes,
        post_ns=u - t,
        post_positions=shared.book.position_bytes,
        code_ns=end - u,
        code_bytes=alphabet.bytes,
    )
    return shared, alphabet, base


def prepare(book, y, posts, codes, mode):
    direct = extension("window_direct")
    api = engine()
    events = 0
    memory = 0
    t = CLOCK()
    if mode == "ondemand":
        index = direct.Match(codes, y)
    elif mode in ("dense", "sparse"):
        index = api.Direct(book.text, y, mode == "sparse")
    else:
        field = posts.query(y)
        events = CLOCK() - t
        memory = field.events.nbytes + field.flow.bytes
        if mode == "wave":
            index = api.Wave(field.flow)
        else:
            index = field.index(int(mode.removeprefix("snapshot")))
        del field
    bill = CLOCK() - t
    return index, bill, events, memory


def trial(book, i, prepped, mix, x, rng):
    shared, codes, _ = prepped
    y = book.queries[i]["all"]
    reference = engine().Direct(book.text, y, False).lookup(x)
    a = y.tolist()
    for (lo, hi), correct in zip(x[:100], reference[:100], strict=True):
        if LCSseq.similarity(book.text[lo:hi].tolist(), a) != correct:
            raise ArithmeticError("Independent bitset mismatch")
    guesses = rng.permutation(METHODS).tolist()
    rows = []
    for run, names in enumerate((guesses, guesses[::-1])):
        for j, mode in enumerate(names):
            index, build, events, workspace = prepare(book, y, shared, codes, mode)
            memory = index.bytes
            for n in SIZES:
                requests = x[:n]
                t = CLOCK()
                result = index.lookup(requests)
                elapsed = CLOCK() - t
                if not np.array_equal(result, reference[:n]):
                    raise ArithmeticError("Incorrect result " + mode)
                rows.append(
                    dict(
                        book=book.id,
                        index=i,
                        group=book.topics[i],
                        tokens=len(y),
                        words=len(book.text),
                        mix=mix,
                        n=n,
                        repeat=run,
                        order=j,
                        method=mode,
                        length=int(np.diff(requests, axis=1).sum()),
                        score=result.sum(),
                        setup_ns=build,
                        event_ns=events,
                        lookup_ns=elapsed,
                        retained=memory,
                        working=workspace,
                        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
                del result
            del index
    return rows


def run(stage):
    if stage not in ("books", "scale", "check"):
        raise ValueError("Check stage")
    engine()
    extension("window_direct")
    start = CLOCK()
    bills = []
    work = []
    population = NATURAL if stage == "books" else SCALE if stage == "scale" else (0,)
    for j in population:
        book = inputs(j)
        common = fixtures(book)
        bills.append(common[2])
        for i in range(len(book.queries) if j < 4 else min(4, len(book.queries))):
            rng = np.random.default_rng(79413 + 10000 * j + i)
            samples = list(batches(len(book.text), rng))
            for mix, x in samples:
                work.extend(trial(book, i, common, mix, x, rng))
            if stage == "check":
                print("smoke", len(work))
                return
            if (i % 10) == 0:
                print(j, i, len(work), round((CLOCK() - start) / 1.0e9, 2), flush=True)
        write("window_books_" + stage, bills)
        write("window_lookup_" + stage, work)
    print("verified", stage, len(work), round((CLOCK() - start) / 1.0e9, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
