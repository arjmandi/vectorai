"""What can an oracle achieve by rearranging the 33 measured services?"""

import csv
import gzip
import json
import sys
from collections import Counter
from fractions import Fraction
from functools import lru_cache

import numpy as np

from src.data import OUT, RESULTS, squad
from src.menu_bound import (
    BASE,
    MASKS,
    MEASURES,
    RIVAL,
    SCALE,
    amount,
    check,
    encode,
    matrix,
    validate,
    verify,
)
from src.menu_search import solve

from .common import write
from .recovery_panels import RANGES, read, workload


@lru_cache(maxsize=16384)
def metric(x):
    return amount(float(x))


def load(job, source, methods):
    tag = "recovery_live_" + job

    def records(kind):
        with (RESULTS / f"{tag}_{kind}.csv").open() as f:
            return list(csv.DictReader(f))

    setups = {
        r["kind"]: amount(float(r["write"])) + amount(float(r["reload"])) for r in records("setup")
    }
    plan = records("plan")
    assert [r["method"] for r in plan] == methods
    fees = [setups[r["kind"]] for r in plan]
    events = records("events")
    rows = {(k["method"], int(k["block"])): k for k in events}
    assert len(rows) == len(events)
    runtime = records("runtime")[0]
    n, block = int(runtime["requests"]), int(runtime["block"])
    assert block == 128 and n == (128 if job == "pilot" else 10_000)
    ids = workload(source)[:n]
    with np.load(RESULTS / f"{tag}.npz", allow_pickle=False) as f:
        choices, order = f["proposals"].transpose(1, 0, 2)
        good = choices == source.labels[ids, None]
        late = good[:, 3:].any(1)
        hard = np.take_along_axis(good, order, axis=1)[:, 3:].any(1)
        truth = f[BASE]
        answers = [f[m] for m in methods]
    assert all(
        np.array_equal(a[:, 0], ids) and np.array_equal(a[:, 6], source.labels[ids] == a[:, 1])
        for a in answers
    )
    blocks = []
    for i, start in enumerate(range(0, n, block)):
        sl = slice(start, start + block)
        bench = truth[sl]
        reference = [metric(x) for x in bench[:, 5]]
        ix = np.flatnonzero(late[sl])
        iy = np.flatnonzero(hard[sl])
        group = []
        for m, a in zip(methods, answers, strict=True):
            record = rows[m, i]
            actual = a[sl]
            assert int(record["n"]) == len(actual)
            time = amount(float(record["seconds"]))
            reader = amount(float(record["time_reader"]))
            select = sum(
                amount(float(record[k] or 0))
                for k in ("time_prediction", "time_decision", "time_preselect", "time_focus")
            )
            diff = [x - metric(y) for x, y in zip(reference, actual[:, 5], strict=True)]
            source_loss = int(bench[:, 6].sum() - actual[:, 6].sum()) * SCALE
            group.append(
                [
                    time,
                    reader,
                    select,
                    sum(diff),
                    source_loss,
                    sum(diff[j] for j in ix),
                    sum(diff[j] for j in iy),
                ]
            )
        blocks.append(group)
    result = dict(setup=fees, blocks=blocks, denom=[n, n, int(late.sum()), int(hard.sum())])
    if not min(result["denom"]):
        raise ValueError(f"{job} lacks a subgroup. Use a larger panel.")
    validate(result, methods)
    with (RESULTS / f"{tag}.csv").open() as f:
        summaries = {r["method"]: r for r in csv.DictReader(f)}
    one = matrix([result], "mix", "protected")
    for k, m in enumerate(methods):
        v = one.blocks[0][k]
        assert abs(v[0] / SCALE - float(summaries[m]["seconds"])) < 2e-10
        assert all(
            abs(q / SCALE / d - float(summaries[BASE][h]) + float(summaries[m][h])) < 1e-10
            for q, d, h in zip(v[1:], result["denom"], MEASURES, strict=True)
        )
    return result


def compare(task, methods):
    group = task.blocks[0]
    assert len(task.blocks) == 1
    available = [
        (v[0], m)
        for m, v in zip(methods, group, strict=True)
        if all(x <= b for x, b in zip(v[1:], task.budget, strict=True))
    ]
    bill, name = min(available)
    return dict(
        rival=group[methods.index(RIVAL)][0], fastest=name, cost=bill, eligible=len(available)
    )


def problem(name, panels, methods, proofs, report, splits, cuts):
    counter = Counter()
    ref = methods.index(BASE)
    totals = [sum(p["denom"][i] for p in panels) for i in range(4)]

    @lru_cache(maxsize=None)
    def trial(scope, criteria, reader=10000, allocate=True, setup=True):
        settings = dict(
            scope=scope, criteria=criteria, reader=reader, allocate=allocate, setup=setup
        )
        p = matrix(panels, **settings)
        competitors = compare(matrix(panels, "mix", criteria), methods)
        bounds, w, prices = solve(p, ref)
        assert bounds == check(p, w, prices)
        key = len(proofs)
        proofs.append(
            dict(
                panel=name,
                settings=settings,
                lo=encode(bounds.low),
                hi=encode(bounds.high),
                weights=[[[i, encode(x)] for i, x in sorted(v.items())] for v in w],
                prices=[encode(x) for x in prices],
            )
        )
        if bounds.high - bounds.low > Fraction(SCALE, 1_000_000):
            print("Gap", name, key, settings, float((bounds.high - bounds.low) / SCALE), flush=True)
        crit = MASKS[criteria]
        used = dict.fromkeys(MEASURES, np.nan)
        penalty = dict.fromkeys(MEASURES, np.nan)
        for h, x, y in zip(crit, bounds.losses, prices, strict=True):
            used[MEASURES[h]] = float(x / SCALE / totals[h])
            penalty[MEASURES[h]] = float(y * totals[h] / 100)
        details = dict(
            panel=name,
            number=key,
            **settings,
            low=float(bounds.low / SCALE),
            high=float(bounds.high / SCALE),
            exact=bounds.exact,
            groups=len(w),
            splits=bounds.active - len(w),
            eligible=competitors["eligible"],
            incumbent=competitors["rival"] / SCALE,
            limit=competitors["rival"] / (2 * SCALE),
            ruled_out=(2 * bounds.low > competitors["rival"]),
            possible=(2 * bounds.high <= competitors["rival"]),
            fastest=competitors["fastest"],
            fast=competitors["cost"] / SCALE,
            strongest=(2 * bounds.low > competitors["cost"]),
            **{"loss_" + k: v for k, v in used.items()},
            **{"price_" + k: v for k, v in penalty.items()},
        )
        report.append(details)
        if reader in (0, 2500, 5000, 7500, 10000):
            weights = Counter()
            for v in w:
                weights.update(v)
            for i, total in weights.items():
                splits.append(
                    dict(
                        panel=name,
                        number=key,
                        **settings,
                        method=methods[i],
                        expected_groups=float(total),
                        fraction=float(total / len(w)),
                    )
                )
        counter[bounds.exact] += 1
        return details

    for goal in MASKS:
        for unit in ("mix", "collection", "block"):
            if unit == "collection" and len(panels) == 1:
                continue
            trial(unit, goal, 10000)
    for scope in ("mix", "block"):
        for goal in ("ordinary", "protected"):
            trial(scope, goal, 10000, False)
            trial(scope, goal, 10000, True, False)
            for share in (0, 2500, 5000, 7500):
                trial(scope, goal, share)
            # How much of reader cost can remain and still halve the old total?
            lo, hi = -1, 10001
            while hi - lo > 1:
                mid = (lo + hi) // 2
                d = trial(scope, goal, mid)
                if d["possible"]:
                    lo = mid
                elif d["ruled_out"]:
                    hi = mid
                else:
                    break
            cuts.append(
                dict(
                    panel=name,
                    scope=scope,
                    criteria=goal,
                    limit=d["limit"],
                    max_feasible_bp=lo,
                    min_impossible_bp=hi,
                    achieved=lo == 10000,
                    infeasible=hi == 0,
                    uncertain=hi - lo > 1,
                )
            )
    print(name, len(methods), totals, sum(counter.values()), "tight", counter[True], flush=True)


def run(quick=False):
    methods = list(json.loads((OUT / "recovery-live.json").read_bytes())["methods"])
    assert len(methods) == len(set(methods)) == 33
    panels = {"test": load("test", squad("test"), methods)}
    proofs = []
    report = []
    split = []
    cuts = []
    if not quick:
        for name, src in read():
            panels[name] = load(name, src, methods)
    for name, p in panels.items():
        problem(name, [p], methods, proofs, report, split, cuts)
    if not quick:
        problem("combined", [panels[k] for k in RANGES], methods, proofs, report, split, cuts)
    record = dict(version=1, scale=SCALE, methods=methods, panels=panels, proofs=proofs)
    packed = gzip.compress(
        json.dumps(record, separators=(",", ":"), allow_nan=False).encode(),
        mtime=0,
        compresslevel=6,
    )
    print("verified", verify(json.loads(gzip.decompress(packed))), "bytes", len(packed), flush=True)
    if quick:
        for x in report:
            if (
                x["reader"] == 10000
                and x["allocate"]
                and x["setup"]
                and x["criteria"] in ("ordinary", "protected")
            ):
                print(x["criteria"], x["scope"], x["low"], x["high"])
        return
    (OUT / "reader-frontier.json.gz").write_bytes(packed)
    write("menu_frontier", report)
    write("menu_prices", split)
    write("menu_need", cuts)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("quick", "all"):
        raise ValueError("Choose quick or all")
    run(sys.argv[1] == "quick")
