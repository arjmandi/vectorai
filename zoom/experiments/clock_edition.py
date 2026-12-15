"""Independent paths over a whole edition. No book identity or reference passages for the reader."""

import json
import sys
import time

import numpy as np

from src.data import CACHE, RESULTS
from src.index import BM
from src.spectral_path import Runs

from .clock_tune import PLAN, WIDTH, execute, setup
from .common import write
from .volume_data import full

STEPS = 2**20
BOOK = RESULTS / "clock_library.npz"
ORDER = RESULTS / "clock_controls.npz"
SCRATCH = CACHE / "clock" / "stream"


def compute(mode):
    f, qs, parts, warm = setup("library")
    plan = json.loads(PLAN.read_bytes())["library"]
    key = "cubic"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    stats = []
    cuts = []
    values = []
    for i, q in enumerate(qs[:8] if mode == "pilot" else qs):
        loc = SCRATCH / f"path-{i}.npz"
        if mode == "resume" and loc.exists():
            with np.load(loc) as t:
                run = Runs(t["start"], t["ids"], STEPS + 1)
                item = json.loads(t["info"].item())
        else:
            run, item = execute(f, q, STEPS, plan[key])
            ids = np.random.default_rng(1168 + i).integers(STEPS + 1, size=6)
            fixed = np.arange(9) * STEPS // 8
            probes = np.unique(np.r_[0, STEPS, ids, fixed])
            y, gaps = f.exact(q, WIDTH, 256.0 * probes / STEPS)
            item.update(
                checked=len(y),
                wrong=int((y != run.get(probes)).any(1).sum()),
                closest=float(gaps.min()),
            )
            if item["wrong"]:
                raise ArithmeticError(f"Check numerical error at question {i}")
            if mode != "pilot":
                np.savez(loc, start=run.start, ids=run.sets, info=json.dumps(item))
        stats.append(dict(probe=i, **item))
        cuts.append(run.start)
        values.append(run.sets)
        if i % 50 == 0:
            print(
                mode,
                i + 1,
                len(qs),
                round(sum(v["seconds"] for v in stats), 3),
                round(np.mean([v["runs"] for v in stats]), 2),
                flush=True,
            )
    prefix = np.r_[0, np.cumsum(list(map(len, cuts)))]
    print(mode, len(stats), prefix[-1], sum(row["seconds"] for row in stats), flush=True)
    if mode != "pilot":
        np.savez_compressed(
            BOOK, parts=parts, offset=prefix, start=np.concatenate(cuts), ids=np.concatenate(values)
        )
        write("clock_streams", stats)
        write("clock_streams_setup", [warm])


def paths():
    with np.load(BOOK) as f:
        ids = f["ids"]
        cuts = f["start"]
        p = f["offset"]
        return f["parts"], [
            Runs(cuts[a:b], ids[a:b], STEPS + 1) for a, b in zip(p[:-1], p[1:], strict=True)
        ]


def inventory(parts):
    docs = []
    questions = []
    for j, m, n in parts:
        x = full(j)
        assert len(x["docs"]) == m and len(x["questions"]) == n
        docs.extend(x["docs"])
        questions.extend(x["questions"])
    return docs, questions


def static():
    f, q, parts, info = setup("library")
    saved, runs = paths()
    np.testing.assert_array_equal(saved, parts)
    k = max(len(np.unique(x.sets)) for x in runs)
    print("Maximum union", k, flush=True)
    k = max(512, k)
    begin = time.perf_counter()
    docs, questions = inventory(parts)
    lexical = BM(docs)
    built = time.perf_counter()
    assert len(questions) == len(q) == len(runs)
    dense = []
    bag = []
    sec = np.zeros(2)
    for pos in range(0, len(q), 16):
        lo = time.perf_counter()
        values = f.canonical(q[pos : pos + 16] @ f.z.T)
        dense.append(sorted_prefix(values, k))
        mid = time.perf_counter()
        bag.append(sorted_prefix(lexical.score(questions[pos : pos + 16]), k))
        second = time.perf_counter()
        sec += [mid - lo, second - mid]
    dense, bag = np.concatenate(dense), np.concatenate(bag)
    for a, b in zip(runs, dense, strict=True):
        if not np.array_equal(a.sets[0], np.sort(b[:WIDTH])):
            raise ArithmeticError("Unfiltered control disagreed with the heat initial condition")
    np.savez_compressed(ORDER, dense=dense, bm=bag)
    meta = dict(
        queries=len(q),
        k=k,
        docs=len(docs),
        bm_build=built - begin,
        static_sort=sec[0],
        bm_sort=sec[1],
    )
    print(meta, flush=True)
    write("clock_controls", [meta])


def sorted_prefix(scores, k):
    n = len(scores)
    answer = np.empty((n, k), "i")
    for j, x in enumerate(scores):
        threshold = np.partition(x, len(x) - k)[len(x) - k]
        y = np.flatnonzero(x > threshold)
        ties = np.flatnonzero(x == threshold)
        active = np.r_[y, ties[: k - len(y)]]
        answer[j] = active[np.lexsort((active, -x[active]))]
    return answer


if __name__ == "__main__":
    for part in sys.argv[1:]:
        assert part in ("pilot", "stream", "resume", "static")
        if part == "static":
            static()
        else:
            compute(part)
