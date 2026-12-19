"""Compute a minimax nested passage for every legal length, including the complete source."""

import resource
import sys
import time

import numpy as np

from src.data import RESULTS
from src.window_flow import Postings, engine, ids

from .common import write
from .window_books import LIMITS, MODES, NATURAL, SCALE, inputs

METHODS = ("minimax", "independent", "left", "right", "short", "long", "center")
CLOCK = time.perf_counter_ns


def focused(c, n, w):
    start = np.clip(c - w // 2, 0, n - w)
    return np.column_stack((start, start + w)).astype(np.int32)


def location(path, field, widths):
    n = field.n
    track = path.spans(widths)
    first = []
    for limit, count in zip(widths, path.best(widths), strict=True):
        possible = field.at(limit, count)
        first.append(possible[0, 0])
    first = np.array(first, dtype=np.int32)
    free = np.column_stack((first, first + widths))
    center = n // 2
    low = path.starts[0] if len(path.starts) else center
    mid = path.starts[-1] + path.optimum[-1] // 2 if len(path.starts) else center
    masks = np.stack(
        [
            track,
            free,
            focused(0, n, widths),
            focused(n, n, widths),
            focused(low, n, widths),
            focused(mid, n, widths),
            focused(center, n, widths),
        ]
    )
    return masks


def record(book, index, mode, posting, bill):
    y = book.queries[index][mode]
    t = CLOCK()
    f = posting.query(y)
    u = CLOCK()
    compile_ns = u - t
    times = {}
    runs = {}
    for trim in (
        (True, False) if (index + book.id + int(mode == "content")) % 2 == 0 else (False, True)
    ):
        start = CLOCK()
        trace = f.progressive(trim)
        times[trim] = CLOCK() - start
        runs[trim] = trace
    v, raw = runs[True], runs[False]
    if v.regret != raw.regret or any(
        not np.array_equal(getattr(v, k), getattr(raw, k))
        for k in ("knots", "optimum", "starts", "count", "probes")
    ):
        raise ArithmeticError("Filtering changed the minimax solution")
    begin = CLOCK()
    w = ids(np.unique(np.r_[v.optimum, LIMITS, 0, f.n]))
    masks = location(v, f, w)
    a = masks[:, :, 0]
    b = masks[:, :, 1]
    bounded = np.arange(len(masks)) != 1
    if not np.all((b - a) == w) or np.any(a < 0) or np.any(b > f.n):
        raise ArithmeticError("Invalid address")
    if np.any(np.diff(a[bounded], axis=1) > 0) or np.any(np.diff(b[bounded], axis=1) < 0):
        raise ArithmeticError("Discontinuous view")
    # Verify all optimal score changes against a separate index.
    idx = f.index(16)
    scores = idx.lookup(masks.reshape(-1, 2)).reshape(masks.shape[:2])
    goal = v.best(w)
    gap = (goal - scores).max(1)
    if gap[0] != v.regret or gap[1] or np.any(gap[bounded] < v.regret):
        raise ArithmeticError("The path certificate failed")
    if len(v.optimum) and not np.array_equal(
        idx.lookup(np.column_stack((v.starts, v.starts + v.optimum))),
        np.arange(1, f.flow.paths + 1),
    ):
        raise ArithmeticError("Incorrect exact-score change")
    witness = int(v.probes[v.probes[:, 0] == v.regret - 1, 1][0]) if v.regret else 0
    data = dict(
        book=book.id,
        index=index,
        group=book.topics[index],
        mode=mode,
        n=f.n,
        tokens=len(y),
        available=f.flow.paths,
        active=f.flow.active,
        knots=len(v.knots),
        regret=v.regret,
        unique=(v.count == 1).sum(),
        probes=len(v.probes),
        obstruction=witness,
        posting_ns=bill,
        build_ns=compile_ns,
        fast_ns=times[True],
        plain_ns=times[False],
        check_ns=CLOCK() - begin,
        retained=v.knots.nbytes,
        frontier=v.optimum.nbytes + v.starts.nbytes + v.count.nbytes,
        proof_bytes=v.probes.nbytes,
        event_bytes=f.events.nbytes,
        field_bytes=f.flow.bytes,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **v.work,
        plain_tested=raw.work["filtered"],
        **{"gap_" + k: int(g) for k, g in zip(METHODS, gap, strict=True)},
    )
    sel = np.searchsorted(w, LIMITS)
    return data, masks[:, sel], scores[:, sel], v


def saved(stage):
    return RESULTS / f"window_schedules_{stage}.npz"


def run(stage):
    if stage not in ("books", "scale", "check"):
        raise ValueError("Check stage")
    engine()
    begin = CLOCK()
    table = []
    books = []
    spans = []
    scores = []
    traces = []
    knots = []
    probes = []
    population = NATURAL if stage == "books" else SCALE if stage == "scale" else (0,)
    for j in population:
        book = inputs(j)
        start = CLOCK()
        posts = Postings(book.text)
        elapsed = CLOCK() - start
        books.append(
            dict(
                book=j,
                n=len(book.text),
                vocabulary=book.vocab,
                prompts=len(book.queries),
                normalized=book.words,
                load=book.load,
                compile_ns=elapsed,
                position_bytes=posts.book.position_bytes,
                source_bytes=book.text.nbytes,
            )
        )
        for i in range(len(book.queries)):
            for mode in MODES if j in NATURAL else ("all",):
                data, masks, value, trace = record(book, i, mode, posts, elapsed)
                table.append(data)
                spans.append(masks)
                scores.append(value)
                knots.append(trace.knots)
                probes.append(trace.probes)
                traces.append(np.stack((trace.optimum, trace.starts, trace.count), axis=1))
            if i % 50 == 0:
                print(stage, j, i, len(table), round((CLOCK() - begin) / 1.0e9, 3), flush=True)
            if stage == "check":
                return
        write("window_progress_" + stage, table)
        write("window_source_" + stage, books)
    out = dict(
        book=[r["book"] for r in table],
        index=[r["index"] for r in table],
        mode=[r["mode"] for r in table],
        method=METHODS,
        limits=LIMITS,
        spans=np.stack(spans),
        scores=np.stack(scores),
    )
    for k, data in (("trace", traces), ("knots", knots), ("probe", probes)):
        out[k] = np.concatenate(data)
        out[k + "_ptr"] = np.r_[0, np.cumsum(list(map(len, data)))]
    if saved(stage).exists():
        with np.load(saved(stage)) as earlier:
            if any(not np.array_equal(earlier[k], v) for k, v in out.items()):
                raise ArithmeticError("Saved schedules changed")
    else:
        np.savez_compressed(saved(stage), **out)
    print("sealed", stage, len(table), round((CLOCK() - begin) / 1.0e9, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
