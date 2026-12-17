"""Verify the interlocking numerical receipts and compare accuracy and cost."""

import sys
from itertools import groupby, product

import numpy as np

from src.beacon_stats import draws
from src.bend import DEPTH, DIM, PIECES, RANK, SIZE, STEPS, TRIALS
from src.bend_reader import LEVELS, RASTERS, changes, labels, verify_rows
from src.portrait import ensure
from src.velocity_store import check_seals

from .bend_read import REPEATS
from .common import write
from .orient_read import POINTS, request
from .orient_report import by, interval, key, load, macro, maximum, ratios, total
from .reader_replay import compare, records

POINT = (
    "adaptive",
    "fixed",
    "analytic",
    "double8",
    *[t + str(k) for t in ("unit", "matrix") for k in TRIALS],
)
PATH = (
    "curve",
    *[t + str(d) for t in ("even", "split") for d in LEVELS],
    *[t + str(m) for t in ("lookup", "raster") for m in RASTERS],
)
ALL = (*POINT, *PATH)
DRAWS = 10000


def ordered(name):
    for k, data in groupby(load(name), key):
        yield k, list(data)


def seal_path(prefix, paths, request_rows):
    """Check all dyadic cells, live counts, measured depths and switch witnesses."""
    leaves = ordered(prefix + "leaves")
    depths = ordered(prefix + "levels")
    for row, point, (item, v), (check, trace) in zip(
        paths, request_rows, leaves, depths, strict=True
    ):
        ensure(
            item == check == key(row) == key(point)
            and len(v) == int(row["leaves"])
            and len(trace) == DEPTH + 1
        )
        n = int(row["n"])
        mark = np.array(
            [[int(a[s]) for s in ("left", "right", "winner", "remaining", "depth")] for a in v]
        )
        mark[:, 2] -= 1
        verify_rows(mark, n, DEPTH)
        lo, hi, c, live, d = mark.T
        w = hi - lo
        reference = np.array([int(a["midpoint"]) - 1 for a in v])
        ok = c >= 0
        correct = c == (item[1] - 1)
        ensure(((reference >= 0) & (reference < n)).all() and (c[ok] == reference[ok]).all())
        count = changes(c)
        both = int(ok[0] and ok[-1])
        hidden = int(count > 0 and row["endpoint0"] == row["endpoint4"])
        k = np.array([float(point["setting"]) * STEPS / 4])
        given = int(labels(mark, k)[0]) + 1
        tests = dict(
            midpoint_checks=ok.sum(),
            resolved=w[ok].sum(),
            correct=w[correct].sum(),
            changed=int(count > 0),
            switches=count,
            both=both,
            hidden=hidden,
            returned=given,
            biggest=np.max(np.where(ok, 0, w)),
            tested=total(trace, "subintervals"),
            candidates=total(trace, "candidates"),
        )
        ensure(
            all(int(row[a]) == b for a, b in tests.items())
            and (given == 0 or point["actual"] == str(given))
        )
        ensure(0 <= int(row["fixed_checks"]) <= 130 and 0 <= int(row["request_checks"]) <= 2)
        if ok[0]:
            ensure(c[0] + 1 == int(row["endpoint0"]))
        if ok[-1]:
            ensure(c[-1] + 1 == int(row["endpoint4"]))
        remaining = PIECES
        for level, h in enumerate(trace):
            selected = (d == level) & ok
            ensure(
                int(h["depth"]) == level
                and int(h["subintervals"]) == remaining
                and int(h["accepted"]) == int(selected.sum())
                and int(h["resolved"]) == w[selected].sum()
                and int(h["correct"]) == w[(d == level) & correct].sum()
                and remaining <= int(h["candidates"]) <= remaining * n
            )
            remaining = 2 * (remaining - int(selected.sum()))
        ensure(int(row["resolved"]) + remaining // 2 == STEPS)
        row["path_bytes"] = int(row["leaves"]) * 20 + 4
        row["missed"] = int(int(row["switches"]) > int(row["grid_switches"]))
        row["present"] = int(given > 0)


def point_table(part, groups, old, books, weights):
    rows = []
    limits = []
    observed = {key(r): r for r in old if r["method"] == "adaptive"}
    size = {k: SIZE for k in ("adaptive", "fixed")}
    size.update(analytic=21992, double8=8 * DIM * 8)
    for k in ("unit", "matrix"):
        size.update({f"{k}{i}": i * DIM * 4 for i in TRIALS})
    for name in POINT:
        v = groups[name]
        ensure(len(v) == len(observed) and list(map(key, v)) == list(observed))
        for r in v:
            bid, j, q = key(r)
            base = observed[bid, j, q]
            n = int(r["n"])
            proof = int(r["proof"])
            win = int(r["winner"])
            ensure(
                r["split"] == part
                and r["actual"] == base["answer"]
                and 1 <= win <= n
                and 1 <= int(r["remaining"]) <= n
                and int(r["agree"]) == int(win == int(r["actual"]))
                and int(r["correct"]) == int(win == j)
                and float(r["setting"]) == request(part, bid, j - 1, q - 1)
                and proof == int(int(r["remaining"]) == 1)
                and (not proof or r["agree"] == "1")
                and n <= int(r["reads"]) <= int(r["depth"]) * n
                and float(r["excess"]) < 1.0e-12
                and float(r["noise"]) < 2.0e-5
                and np.isfinite(float(r["error"]))
            )
            if name == "analytic":
                ensure(
                    r["winner"] == base["choice"]
                    and r["proof"] == base["certified"]
                    and r["reads"] == base["reads"]
                )
            if name == "fixed":
                ensure(int(r["depth"]) == RANK and int(r["reads"]) == n * RANK)
        per = by(v, "book")
        reads = total(v, "reads")
        ceiling = total(v, "n") * RANK
        rows.append(
            dict(
                split=part,
                method=name,
                requests=len(v),
                per_chapter=size[name],
                proof=total(v, "proof"),
                agreement=total(v, "agree"),
                hits=total(v, "correct"),
                projections=reads,
                maximum=ceiling,
                share=reads / ceiling,
                correct=np.mean([macro(per[k], "correct") for k in books]),
                worst=maximum(v, "error"),
                native=maximum(v, "noise"),
                excess=maximum(v, "excess"),
            )
        )
        for key_name in ("proof", "agree", "correct", "reads"):
            if key_name == "correct":
                a = weights @ np.array([macro(per[k], key_name) for k in books]) / len(books)
            else:
                den = [
                    total(per[k], "n") * RANK if key_name == "reads" else len(per[k]) for k in books
                ]
                a = ratios(weights, [total(per[k], key_name) for k in books], den)
            limits.append(dict(split=part, method=name, measure=key_name, **interval(a)))
    return rows, limits


def path_table(part, paths, books, weights):
    group = by(paths, "book")
    allrows = []
    for bid in books:
        v = group[bid]
        row = dict(split=part, book=bid, requests=len(v), n=int(v[0]["n"]), ticks=len(v) * STEPS)
        ensure(len(by(v, "chapter")) == row["n"])
        row.update(
            {
                s: total(v, s)
                for s in (
                    "leaves",
                    "tested",
                    "candidates",
                    "fixed_checks",
                    "midpoint_checks",
                    "request_checks",
                    "resolved",
                    "correct",
                    "changed",
                    "switches",
                    "hidden",
                    "both",
                    "present",
                    "missed",
                    "path_bytes",
                )
            }
        )
        row["biggest"] = int(maximum(v, "biggest"))
        row["chapter_correct"] = macro(v, "correct") / STEPS
        row["chapter_possible"] = row["chapter_correct"] + 1 - macro(v, "resolved") / STEPS
        allrows.append(row)
    other = []
    for key_name in (
        "resolved",
        "chapter_correct",
        "chapter_possible",
        "changed",
        "hidden",
        "missed",
        "switches",
        "leaves",
        "candidates",
        "tested",
        "present",
        "path_bytes",
    ):
        denom = [
            v["ticks"]
            if key_name == "resolved"
            else 1
            if key_name.startswith("chapter_")
            else v["requests"]
            for v in allrows
        ]
        values = ratios(weights, [v[key_name] for v in allrows], denom)
        other.append(dict(split=part, measure=key_name, **interval(values)))
    return allrows, other


def level_table(part, prefix, paths):
    full = by(paths, "book")
    data = by(load(prefix + "levels"), "depth")
    entries = []
    accepted = covered = hit = tested = candidates = 0
    base = total(paths, "n")
    for d in range(DEPTH + 1):
        block = data[str(d)]
        accepted += total(block, "accepted")
        covered += total(block, "resolved")
        hit += total(block, "correct")
        tested += total(block, "subintervals")
        candidates += total(block, "candidates")
        uniform = PIECES << d
        ens = len(paths) * STEPS
        entries.append(
            dict(
                split=part,
                depth=d,
                books=len(full),
                requests=len(paths),
                tested=tested,
                candidates=candidates,
                all_intervals=len(paths) * uniform,
                all_candidates=base * uniform,
                accepted=accepted,
                coverage=covered / ens,
                correct=hit / ens,
                upper=(hit + ens - covered) / ens,
            )
        )
    uniform = []
    for tag, v in by(load(prefix + "uniform"), "method").items():
        for d, entry in by(v, "depth").items():
            ensure(list(map(key, entry)) == list(map(key, paths)))
            saved = entries[int(d)]
            cases = total(entry, "tested")
            candidates = total(entry, "candidates")
            exact = total(entry, "correct") / ens
            covered = total(entry, "resolved") / ens
            if tag == "even":
                ensure(cases == saved["all_intervals"] and candidates == saved["all_candidates"])
            else:
                ensure(
                    cases == saved["tested"]
                    and candidates == saved["candidates"]
                    and exact == saved["correct"]
                    and covered == saved["coverage"]
                )
            uniform.append(
                dict(
                    split=part,
                    depth=d,
                    method=tag,
                    requests=len(entry),
                    tested=cases,
                    candidates=candidates,
                    coverage=covered,
                    correct=exact,
                    upper=exact + 1 - covered,
                )
            )
    return entries, uniform


def raster_table(part, prefix, paths):
    grid = by(load(prefix + "rasters"), "grid")
    summary = []
    for size in RASTERS:
        v = grid[str(size)]
        ensure(list(map(key, v)) == list(map(key, paths)))
        for r, p in zip(v, paths, strict=True):
            ensure(
                int(r["unknown"]) + int(p["resolved"]) == STEPS
                and 0 <= int(r["wrong"]) <= int(p["resolved"])
                and 0 <= int(r["different"]) <= int(r["compared"]) <= size
                and 0 <= int(r["grid65_error"]) <= 65
            )
        wrong = total(v, "wrong")
        unclear = total(v, "unknown")
        lost = [int(r["switches"]) < int(p["switches"]) for r, p in zip(v, paths, strict=True)]
        summary.append(
            dict(
                split=part,
                grid=size,
                requests=len(v),
                switches=total(v, "switches"),
                changed=sum(int(r["switches"]) > 0 for r in v),
                fewer=sum(lost),
                different=total(v, "different"),
                compared=total(v, "compared"),
                grid65_error=total(v, "grid65_error"),
                incorrect_lower=wrong / (len(v) * STEPS),
                incorrect_upper=(wrong + unclear) / (len(v) * STEPS),
                any_proved_wrong=sum(int(r["wrong"]) > 0 for r in v),
            )
        )
    return summary


def reference_settings(part, books, paths, weights):
    rows = []
    grouped = by(load(f"orient_{part}_profiles"), "setting")
    grouped = {float(u): x for u, x in grouped.items()}
    for t in POINTS:
        v = grouped[t]
        ensure(list(map(key, paths)) == list(map(key, v)))
        if t in (0.0, 4.0):
            ensure(
                all(
                    u["address"] == r["endpoint" + str(int(t))]
                    for u, r in zip(v, paths, strict=True)
                )
            )
        group = by(v, "book")
        prob = weights @ np.array([macro(group[bid], "top") for bid in books]) / len(books)
        rows.append(dict(split=part, setting=t, requests=len(v), **interval(prob)))
    return rows


def timing(part, books, stamps, points, compilers, encoders, first_build):
    output = []
    point = {p["method"]: p for p in points}
    expect = set(product(range(REPEATS), books, ALL))
    for row in stamps:
        item = int(row["round"]), row["book"], row["method"]
        ensure(
            row["split"] == part
            and item in expect
            and float(row["complete"]) >= float(row["seconds"]) > 0
        )
        expect.remove(item)
    ensure(not expect)
    time = by(stamps, "method")
    compiled = by(compilers, "method")
    others = by(first_build, "kind")
    ensure(set(time) == set(ALL) and set(compiled) == {"curve", *[f"unit{k}" for k in TRIALS]})
    for name in ALL:
        v = time[name]
        grouped = by(v, "round")

        def cost(k, grouped=grouped):
            return np.array([sum(float(y[k]) for y in grouped[str(i)]) for i in range(REPEATS)])

        raw = cost("seconds")
        all_time = cost("complete")
        if name in ("analytic", "double8"):
            info = others["adaptive" if name == "analytic" else "unit8"]
        elif name.startswith(("matrix", "unit")):
            info = compiled[name.replace("matrix", "unit")]
        elif name.startswith("raster"):
            info = compiled["unit11"]
        else:
            info = compiled["curve"]
        ensure(len(info) == len(books) and set(d["book"] for d in info) == set(books))
        write_time = sum(float(t[k]) for t in info for k in ("read", "compile", "save"))
        reopen = sum(float(t["reopen"]) for t in info)
        encoder = sum(float(t["seconds"]) for t in encoders)
        req = total(encoders, "requests")
        bytes_ = total(info, "bytes")
        if name in point:
            ensure(bytes_ == sum(int(d["n"]) for d in info) * point[name]["per_chapter"])
        output.append(
            dict(
                split=part,
                method=name,
                task="point" if name in POINT else "path",
                requests=req,
                bytes=bytes_,
                prepare=write_time,
                reopen=reopen,
                encode=encoder,
                minimum=all_time.min(),
                median=np.median(all_time),
                maximum=all_time.max(),
                kernel=np.median(raw),
                us=1.0e6 * np.median(all_time) / req,
            )
        )
    return output


def prices(part, times, points):
    costs = {r["method"]: r for r in times}
    main = costs["adaptive"]
    baseline = costs["analytic"]
    answers = {p["method"]: p for p in points}
    n = main["requests"]
    all_prices = []
    for name in POINT:
        other = costs[name]
        savings = (other["median"] - main["median"]) / n
        invest = main["prepare"] - other["prepare"]
        pay = max(0.0, invest) / savings if savings > 0 else -1.0
        all_prices.append(
            dict(
                split=part,
                method=name,
                requests=n,
                agreement=answers[name]["agreement"] / n,
                certified=answers[name]["proof"] / n,
                ratio=other["median"] / main["median"],
                kernel_ratio=other["kernel"] / main["kernel"],
                with_embedding=(other["median"] + main["encode"])
                / (main["median"] + main["encode"]),
                break_even=pay,
                delta_setup=invest,
                delta_s=savings,
            )
        )
    ensure(baseline["requests"] == n)
    path = costs["curve"]
    repeated = []
    for m in RASTERS:
        direct = costs[f"raster{m}"]["median"]
        lookup = costs[f"lookup{m}"]["median"]
        held = path["median"]
        diff = direct - lookup
        repeated.append(
            dict(
                split=part,
                grid=m,
                n=n,
                construction=held,
                lookup=lookup,
                direct=direct,
                first=direct / (held + lookup),
                reuse=direct / lookup,
                break_even=held / diff if diff > 0 else -1,
                first_with_question=(direct + main["encode"]) / (held + lookup + main["encode"]),
            )
        )
    return all_prices, repeated


def collect(part):
    prefix = f"bend_{part}_"
    prior = f"orient_{part}_"
    queries = records(prior + "questions")
    bids = [r["book"] for r in queries]
    weights = draws([len(bids)], n=DRAWS, seed=610071)
    paths = list(load(prefix + "paths"))
    ensure((len(bids), len(paths)) == ((19, 1312) if part == "val" else (15, 949)))
    groups = by(load(prefix + "points"), "method")
    ensure(set(groups) == set(POINT))
    seal_path(prefix, paths, groups["adaptive"])
    observations = {}
    observations["points_summary"], observations["limits"] = point_table(
        part, groups, load(prior + "answers"), bids, weights
    )
    observations["books"], observations["paths_summary"] = path_table(part, paths, bids, weights)
    observations["levels_summary"], observations["uniform_summary"] = level_table(
        part, prefix, paths
    )
    observations["raster_summary"] = raster_table(part, prefix, paths)
    observations["settings"] = reference_settings(part, bids, paths, weights)
    observations["clock"] = timing(
        part,
        bids,
        records(prefix + "times"),
        observations["points_summary"],
        records(prefix + "records"),
        queries,
        records(prior + "records"),
    )
    observations["prices"], observations["repeat"] = prices(
        part, observations["clock"], observations["points_summary"]
    )
    return observations


def run(part, export):
    check_seals(
        "BEND-PLAN",
        "BEND-TEST",
        "BEND-ANALYSIS",
        "BEND-SERVICE",
        "BEND-" + part.upper() + "-RECORDS",
        "BEND-" + part.upper() + "-REQUESTS",
        "ORIENT-" + part.upper() + "-RECORDS",
        "ORIENT-" + part.upper() + "-REQUESTS",
    )
    for name, data in collect(part).items():
        file = f"bend_{part}_{name}"
        if export:
            write(file, data)
        print(name, compare(records(file), data), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"], ["val", "export"], ["test", "export"]))
    run(sys.argv[1], len(sys.argv) == 3)
