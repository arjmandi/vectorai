"""Compare projected direction enclosures on real point requests and narrow changes."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from src.bend import SIZE, STEPS
from src.cone import TRIALS, build, load, price
from src.cone_reader import check, controls, point
from src.data import CACHE, OUT, RESULTS
from src.orient_compare import raw_scores
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest

from . import bend_build, bend_read, orient_build
from .common import write
from .emphasis_write import store_csv
from .reader_replay import records

HOME = CACHE / "cone"
SELECT = OUT / "cone-choice.json"
REPEATS = 11
CANDIDATES = {f"k{k}p{p}": (k, p) for k, p in TRIALS}
ORIGINAL = ("matrix", "compiled", "bend")


def variants(split):
    if split == "val":
        return CANDIDATES
    check_seals("CONE-CHOICE")
    d = json.loads(SELECT.read_bytes())
    ensure(set(d) == {"time", "projections"})
    return {name: CANDIDATES[name] for name in d.values()}


def build_all(split, bid, pair, designs):
    HOME.mkdir(exist_ok=True, parents=True)
    b, c = pair
    library = {}
    info = []
    for name, (k, p) in designs.items():
        dest = HOME / f"{split}-{bid}-{name}.bin"
        a = clock()
        rec = build(b, c, k, p)
        y = clock()
        rec.save(dest)
        u = clock()
        nxt = load(dest, k, p)
        end = clock()
        ensure(nxt.size == dest.stat().st_size == price(k, p) * len(b) <= SIZE * len(b))
        ensure(
            all(
                np.array_equal(getattr(rec, v), getattr(nxt, v))
                for v in ("basis", "control", "panel")
            )
        )
        library[name] = nxt
        info.append(
            dict(
                split=split,
                book=bid,
                method=name,
                n=len(b),
                k=k,
                p=p,
                bytes=nxt.size,
                compile=y - a,
                save=u - y,
                reopen=end - u,
                sha=digest(dest),
                radius=nxt.panel[:, :, -1].mean(),
                wide=int((nxt.panel[:, :, -1] >= 4).sum()),
            )
        )
    return library, info


def suite(curve, unit, library):
    return {
        **controls(curve, unit),
        **{name: lambda t, z, r=rec: point(t, z, r) for name, rec in library.items()},
    }


def measure(split, bid, n, t, z, methods, repeat=REPEATS):
    rows = []
    rng = np.random.default_rng([419, int(bid)])
    names = list(methods)
    for task, m in (("batch", len(t)), ("first", 1)):
        times, queries = t[:m], z[:m]
        warm = {name: fn(times, queries) for name, fn in methods.items()}
        for i in range(repeat):
            for slot, index in enumerate(rng.permutation(len(methods))):
                name = names[int(index)]
                fn = methods[name]
                a = clock()
                out = fn(times, queries)
                seconds = clock() - a
                ensure(np.array_equal(out, warm[name]) and seconds > 0.0)
                rows.append(
                    dict(
                        split=split,
                        book=bid,
                        n=n,
                        requests=m,
                        task=task,
                        round=i,
                        slot=slot,
                        method=name,
                        seconds=seconds,
                    )
                )
                del out
    return rows


def answers(curve, unit, library, t, z, truth):
    out = {}
    for name, fn in controls(curve, unit).items():
        y = fn(t, z)
        if name != "bend":
            y = np.column_stack(
                [y, np.zeros((len(y), 2), dtype=int), np.full(len(y), 11 * len(unit))]
            )
        out[name] = (y, None)
    for name, rec in library.items():
        out[name] = check(t, z, rec, truth)
    return out


def describe(split, bid, curve, unit, library, t, z, keys, truth):
    target = truth.argmax(1)
    ensure(np.all((truth == truth.max(1, keepdims=True)).sum(1) == 1))
    out = answers(curve, unit, library, t, z, truth)
    rows = []
    for name, (ans, stats) in out.items():
        for i, (chapter, ref) in enumerate(keys):
            a, c, d, charged = map(int, ans[i])
            rows.append(
                dict(
                    split=split,
                    book=bid,
                    chapter=int(chapter) + 1,
                    reference=int(ref) + 1,
                    n=len(unit),
                    method=name,
                    setting=t[i],
                    oracle=int(target[i]) + 1,
                    winner=a + 1,
                    agree=int(a == target[i]),
                    correct=int(a == chapter),
                    proof=int(d == 1),
                    initial=c if name in library else 0,
                    left=d,
                    reads=charged,
                    first_loss=int(stats["first_loss"][i]) if stats else 0,
                    final_loss=int(stats["final_loss"][i]) if stats else 0,
                    excess=stats["excess"][i] if stats else 0.0,
                    width=stats["first_width"][i] if stats else 0.0,
                    after=stats["final_width"][i] if stats else 0.0,
                    rounding=stats["product_error"][i] if stats else 0.0,
                    paid=stats["product_paid"][i] if stats else 0.0,
                )
            )
    return rows


def ambiguous():
    d = defaultdict(list)
    with gzip.open(RESULTS / "bend_test_leaves.csv.gz", "rt") as f:
        for x in csv.DictReader(f):
            if x["winner"] == "0":
                ensure(int(x["right"]) - int(x["left"]) == 1 and int(x["remaining"]) > 1)
                d[x["book"]].append(
                    (
                        (int(x["chapter"]) - 1, int(x["reference"]) - 1),
                        (int(x["left"]) + int(x["right"])) * (2.0 / STEPS),
                        int(x["midpoint"]) - 1,
                    )
                )
    ensure(sum(map(len, d.values())) == 25366)
    return d


def settings(bid, keys, leaves):
    idx = {k: i for i, k in enumerate(keys)}
    rng = np.random.default_rng([29066, int(bid)])
    yield "uniform", np.repeat(np.arange(len(keys)), 2), rng.uniform(0.0, 4.0, len(keys) * 2), None
    if leaves:
        yield (
            "boundary",
            np.array([idx[x[0]] for x in leaves]),
            np.array([x[1] for x in leaves]),
            np.array([x[2] for x in leaves]),
        )


def probes(bid, chapters, curve, unit, library, keys, z, leaves):
    """Check all settings in blocks. Compress the stress results to counts per book."""
    rows = []
    for label, idx, t, prior in settings(bid, keys, leaves):
        by = defaultdict(list)
        for start in range(0, len(t), 256):
            sel = slice(start, start + 256)
            h = t[sel]
            q = z[idx[sel]]
            truth = raw_scores(chapters, h, q)
            target = truth.argmax(1)
            if prior is not None:
                ensure(np.array_equal(target, prior[sel]))
            for name, (ans, stats) in answers(curve, unit, library, h, q, truth).items():
                a, c, d, paid = ans.T
                proof = d == 1
                by[name].append(
                    dict(
                        queries=len(a),
                        proved=int(proof.sum()),
                        wrong=int((proof & (a != target)).sum()),
                        matched=int((a == target).sum()),
                        unresolved=int((a == -1).sum()),
                        refined=int((c > 1).sum()) if stats else 0,
                        reads=int(paid.sum()),
                        first_loss=int(stats["first_loss"].sum()) if stats else 0,
                        final_loss=int(stats["final_loss"].sum()) if stats else 0,
                        excess=float(stats["excess"].max()) if stats else 0.0,
                        rounding=float(stats["product_error"].max()) if stats else 0.0,
                    )
                )
        for name, data in by.items():
            summary = {
                k: (max if k in ("excess", "rounding") else sum)(row[k] for row in data)
                for k in data[0]
            }
            ensure(summary["queries"] == len(idx))
            rows.append(dict(book=bid, n=len(chapters), sample=label, method=name, **summary))
    return rows


def run(split):
    ensure(split in ("val", "test"))
    check_seals(
        "CONE-PLAN",
        "CONE-TEST",
        "CONE-MATH",
        "CONE-READER",
        "CONE-SERVICE",
        "BEND-FIELD",
        "BEND-READER",
        "BEND-SERVICE",
        "BEND-BUILD",
        "BEND-" + split.upper() + "-RECORDS",
        "BEND-" + split.upper() + "-REQUESTS",
        "ORIENT-BUILD",
        "ORIENT-" + split.upper() + "-REQUESTS",
        "VOICE-" + split.upper() + "-POSITIONS",
        "VOICE-ARRAYS",
    )
    designs = variants(split)
    source = {(v["book"], v["method"]): v for v in records(f"bend_{split}_records")}
    queries = {v["book"]: v for v in records(f"orient_{split}_questions")}
    tables = {k: [] for k in ("records", "times", "points")}
    if split == "test":
        extra = ambiguous()
        tables["stress"] = []
    total = 0
    start = clock()
    for i, (bid, meta, info) in enumerate(orient_build.manifest(split)):
        chapters = orient_build.load(split, bid, meta=meta, info=info)
        curve = bend_build.reopen(source[bid, "curve"])
        unit = bend_build.reopen(source[bid, "unit11"])
        n = len(chapters)
        ensure(n == len(unit) == len(curve[0]))
        library, notes = build_all(split, bid, curve, designs)
        tables["records"] += notes
        t, z, keys = bend_read.questions(split, bid, n, queries[bid])
        methods = suite(curve, unit, library)
        tables["times"] += measure(split, bid, n, t, z, methods)
        truth = raw_scores(chapters, t, z)
        tables["points"] += describe(split, bid, curve, unit, library, t, z, keys, truth)
        if split == "test":
            tables["stress"] += probes(bid, chapters, curve, unit, library, keys, z, extra[bid])
        total += len(t)
        print(
            split, bid, i + 1, total, len(tables["points"]), round(clock() - start, 3), flush=True
        )
    ensure(total == (1312 if split == "val" else 949))
    prefix = f"cone_{split}_"
    for k, data in tables.items():
        if k == "points":
            store_csv(RESULTS / (prefix + k + ".csv.gz"), data)
        else:
            write(prefix + k, data)
    print("verified", split, {k: len(v) for k, v in tables.items()}, flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 2)
    run(sys.argv[1])
