"""Commit answers, interval witnesses and timings of the chapter experiment."""

import sys
from time import perf_counter as clock

import numpy as np

from src.bend import DEPTH, DIM, RANK, STEPS, TRIALS, arrays, coefficients
from src.bend_reader import (
    LEVELS,
    RASTERS,
    changes,
    measure_raster,
    path_check,
    point_check,
    read,
)
from src.data import RESULTS
from src.orient import normalize
from src.orient_compare import raw_scores
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest

from . import bend_build as build
from . import orient_build as old
from .common import write
from .emphasis_write import store_csv
from .orient_read import request
from .reader_replay import records

REPEATS = 5
NAMES = ("points", "paths", "leaves", "rasters", "levels", "uniform", "times")


def questions(split, bid, n, note):
    if split == "train":
        path = old.voice.location(split, bid, "ref")
        with np.load(path) as a:
            z = normalize(a["x"])
            keys = [(i, j) for i, m in enumerate(np.diff(a["ptr"])) for j in range(m)]
        t = np.array([request(split, bid, i, j) for i, j in keys])
    else:
        path = old.HOME / f"{split}-{bid}-questions.npz"
        ensure(note["book"] == bid and digest(path) == note["sha"])
        with np.load(path) as a:
            z = normalize(a["vectors"])
            keys = list(map(tuple, a["index"]))
            t = a["time"]
        ensure(
            len(t) == int(note["requests"])
            and np.array_equal(t, [request(split, bid, i, j) for i, j in keys])
        )
    ensure(
        z.shape == (len(t), DIM)
        and len(set(keys)) == len(t)
        and set(i for i, _ in keys) == set(range(n))
    )
    return t, z, keys


def time_suite(split, bid, n, requests, methods, results, point, repeat):
    rng = np.random.default_rng([314016, int(bid), int(point)])
    rows = []
    for run in methods.values():
        run()
    names = list(methods)
    for i in range(repeat):
        for slot, j in enumerate(rng.permutation(len(methods))):
            name = names[j]
            run = methods[name]
            start = clock()
            output = run()
            elapsed = clock() - start
            complete = elapsed
            if point:
                winners = read(name, output)
                held = (
                    output[0].sum(axis=1) == 1
                    if name in ("adaptive", "fixed", "analytic")
                    else False
                )
                complete = clock() - start
                ensure(
                    np.array_equal(winners, results[name]["winner"])
                    and np.all(held == results[name]["certified"])
                )
                del winners, held
            elif isinstance(output, tuple):
                ensure(
                    all(np.array_equal(x, y) for x, y in zip(output, results[name], strict=True))
                )
            else:
                ensure(np.array_equal(output, results[name]))
            rows.append(
                dict(
                    split=split,
                    book=bid,
                    n=n,
                    requests=requests,
                    round=i,
                    slot=slot,
                    method=name,
                    task="point" if point else "path",
                    seconds=elapsed,
                    complete=complete,
                )
            )
            del output
    return rows


def path_rows(info, owner, setting, values, checks, midpoints, exact, rows):
    ptr, leaf, count = values["curve"]
    for i, base in enumerate(info):
        left, right = ptr[i : i + 2]
        cells = leaf[left:right]
        widths = (cells[:, 1] - cells[:, 0]).astype(int)
        winner = cells[:, 2]
        definite = winner >= 0
        correct = winner == owner[i]
        decided = int(widths[definite].sum())
        success = int(widths[correct].sum())
        switches = changes(winner)
        sure_endpoints = bool(definite[0] and definite[-1])
        hidden = bool(switches > 0 and exact[i, 0] == exact[i, -1])
        pos = min(
            len(winner) - 1, np.searchsorted(cells[:, 1], setting[i] * (STEPS / 4), side="right")
        )
        rows["paths"].append(
            dict(
                **base,
                leaves=len(cells),
                tested=int(count[i, :, 0].sum()),
                candidates=int(count[i, :, 1].sum()),
                fixed_checks=checks[i, 0],
                request_checks=checks[i, 1],
                midpoint_checks=int(definite.sum()),
                resolved=decided,
                correct=success,
                changed=int(switches > 0),
                switches=switches,
                endpoint0=exact[i, 0] + 1,
                endpoint4=exact[i, -1] + 1,
                both=int(sure_endpoints),
                hidden=int(hidden),
                grid_switches=changes(exact[i]),
                returned=winner[pos] + 1,
                biggest=int(np.max(np.where(definite, 0, widths))),
            )
        )
        for (start, end, choice, live, depth), actual in zip(
            cells, midpoints[left:right], strict=True
        ):
            rows["leaves"].append(
                dict(
                    **base,
                    left=start,
                    right=end,
                    winner=choice + 1,
                    remaining=live,
                    depth=depth,
                    midpoint=actual + 1,
                )
            )
        for d in range(DEPTH + 1):
            here = (cells[:, 4] == d) & definite
            rows["levels"].append(
                dict(
                    **base,
                    depth=d,
                    subintervals=count[i, d, 0],
                    candidates=count[i, d, 1],
                    accepted=int(here.sum()),
                    resolved=int(widths[here].sum()),
                    correct=int(widths[here & correct].sum()),
                )
            )
        for d in LEVELS:
            for tag in ("even", "split"):
                p, ent, bill = values[tag + str(d)]
                ends = ent[p[i] : p[i + 1]]
                covered = ends[:, 2] >= 0
                amount = ends[:, 1] - ends[:, 0]
                rows["uniform"].append(
                    dict(
                        **base,
                        depth=d,
                        method=tag,
                        tested=int(bill[i, :, 0].sum()),
                        candidates=int(bill[i, :, 1].sum()),
                        resolved=int(amount[covered].sum()),
                        correct=int(amount[ends[:, 2] == owner[i]].sum()),
                    )
                )
        for m in RASTERS:
            raster = values[f"raster{m}"][i]
            predicted = values[f"lookup{m}"][i]
            comparison = measure_raster(predicted, raster, cells)
            rows["rasters"].append(
                dict(
                    **base,
                    grid=m,
                    grid65_error=int(np.count_nonzero(raster[:: (m - 1) // 64] != exact[i])),
                    **comparison,
                )
            )


def book(split, bid, chapters, curve, prior, controls, query, repeat):
    n = len(chapters)
    t, z, keys = query
    info = [
        dict(split=split, book=bid, chapter=int(i) + 1, reference=int(j) + 1, n=n) for i, j in keys
    ]
    owners = np.array([i for i, _ in keys], int)
    truth = raw_scores(chapters, t, z)
    target = truth.argmax(1)
    ensure((np.sum(truth == truth.max(1, keepdims=True), axis=1) == 1).all())
    rows = {k: [] for k in NAMES}
    out, point = point_check(curve, prior, controls, t, z, truth)
    for method, v in out.items():
        for i, base in enumerate(info):
            rows["points"].append(
                dict(
                    **base,
                    method=method,
                    setting=t[i],
                    actual=target[i] + 1,
                    winner=v["winner"][i] + 1,
                    agree=int(v["winner"][i] == target[i]),
                    correct=int(v["winner"][i] == owners[i]),
                    proof=int(v["certified"][i]),
                    remaining=v["remaining"][i],
                    reads=v["reads"][i],
                    depth=v["depth"][i],
                    noise=v["noise"][i],
                    error=v["error"][i],
                    excess=v["excess"][i],
                )
            )
    values, paths, checks, mids, exact = path_check(curve, controls, chapters, z, t, truth)
    path_rows(info, owners, t, values, checks, mids, exact, rows)
    rows["times"] = time_suite(split, bid, n, len(t), point, out, True, repeat)
    rows["times"] += time_suite(split, bid, n, len(t), paths, values, False, repeat)
    return rows


def demo():
    from .voice_fit import restore, setup

    pair = setup(), restore(old.voice.HOME / "pilot.npz")
    for bid in ("20", "1404"):
        chapters = old.load("train", bid, pair)
        curve = arrays(chapters)
        prior = {k: old.pack(chapters, k) for k in ("adaptive", "unit8")}
        controls = {f"unit{k}": coefficients(chapters, k) for k in TRIALS}
        q = questions("train", bid, len(chapters), None)
        rows = book("train", bid, chapters, curve, prior, controls, q, 1)
        main = [r for r in rows["points"] if r["method"] == "adaptive"]
        paths = rows["paths"]
        print(
            "verified",
            bid,
            len(main),
            sum(r["proof"] for r in main),
            len(rows["leaves"]),
            sum(r["changed"] for r in paths),
            sum(r["hidden"] for r in paths),
            round(sum(r["resolved"] for r in paths) / len(main) / STEPS, 7),
            round(sum(r["reads"] for r in main) / len(chapters) / len(main) / RANK, 5),
            flush=True,
        )


def run(split):
    check_seals(
        "BEND-READER",
        "BEND-CHECKS",
        "BEND-PLAN",
        "BEND-TEST",
        "BEND-BUILD",
        "BEND-FIELD",
        "BEND-SERVICE",
        "VOICE-ARRAYS",
        "ORIENT-BUILD",
        "ORIENT-READER",
        "VOICE-" + split.upper() + "-POSITIONS",
        "ORIENT-" + split.upper() + "-REQUESTS",
        "ORIENT-" + split.upper() + "-RECORDS",
        "BEND-" + split.upper() + "-RECORDS",
    )
    grouped = {k: [] for k in NAMES}
    source = {(v["book"], v["method"]): v for v in records(f"bend_{split}_records")}
    earlier = {(v["book"], v["kind"]): v for v in records(f"orient_{split}_records")}
    queries = {v["book"]: v for v in records(f"orient_{split}_questions")}
    total = 0
    start = clock()
    for i, (bid, meta, info) in enumerate(old.manifest(split)):
        chapters = old.load(split, bid, meta=meta, info=info)
        curve = build.reopen(source[bid, "curve"])
        prior = {k: old.unpack(earlier[bid, k]) for k in ("adaptive", "unit8")}
        controls = {f"unit{k}": build.reopen(source[bid, f"unit{k}"]) for k in TRIALS}
        q = questions(split, bid, len(chapters), queries[bid])
        rows = book(split, bid, chapters, curve, prior, controls, q, REPEATS)
        for k, r in rows.items():
            grouped[k].extend(r)
        total += len(rows["paths"])
        print(split, bid, i + 1, total, len(rows["leaves"]), round(clock() - start, 3), flush=True)
    ensure(total == (1312 if split == "val" else 949))
    prefix = f"bend_{split}_"
    for k, data in grouped.items():
        if k == "times":
            write(prefix + k, data)
        else:
            store_csv(RESULTS / (prefix + k + ".csv.gz"), data)
    print("verified", split, {k: len(data) for k, data in grouped.items()}, flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["pilot"]))
    if sys.argv[1] == "pilot":
        demo()
    else:
        run(sys.argv[1])
