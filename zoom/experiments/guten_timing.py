"""Benchmark identical nested problems with dense and sparse integration."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf, check
from src.guten_bank import restrict
from src.guten_delivery import deliver, verify
from src.guten_direct import common
from src.guten_display import FORECASTS, PICKS, forecasts, label
from src.guten_windows import ROWS, solve
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog, inputs
from .guten_forecast import load
from .guten_show import CHOICE, read
from .reader_replay import compare, records

NAMES = ("sparse", "dense", "grid4", "grid16", "common", "delivery")
STEPS = {"sparse": 1, "dense": 1, "grid4": 4, "grid16": 16}
SEED = 201219
TRIALS = len(NAMES)
PREFIX = "guten_timing_"


def run(k, shelf, terms, starts):
    if k == "delivery":
        return deliver(shelf, starts)
    n = shelf.n
    if k == "common":
        return [common(*a, n) for a in terms]
    step = STEPS[k]
    sparse = k != "dense"
    return [solve(*a, n, step=step, sparse=sparse) for a in terms]


def compare_results(current, reference):
    diff = 0
    for a, b in zip(current, reference, strict=True):
        diff += np.count_nonzero(a.start != b.start) + np.count_nonzero(a.gain != b.gain)
    return int(diff)


def confirm(k, result, shelf, plan, case):
    s, f = case
    starts = plan.starts
    credit = plan.gain
    idx = plan.methods.index(label("plan", s, f))
    if k == "delivery":
        return 0, verify(shelf, starts[:, idx], result)
    if k == "common":
        x, y, _ = zip(*result, strict=True)
        a, b = np.stack(x), np.stack(y)
        j = plan.methods.index(label("common", s, f))
        check(np.array_equal(a, starts[:, j]) and np.array_equal(b, credit[:, j]))
        return 0, {}
    x = np.stack([r.start for r in result])
    g = np.stack([r.gain for r in result])
    amount = int(np.stack([r.work for r in result]).sum())
    if k in ("sparse", "dense"):
        mask = [plan.methods.index(label(name, s, f)) for name in ROWS]
        check(np.array_equal(x, starts[:, mask]) and np.array_equal(g, credit[:, mask]))
    else:
        j = plan.methods.index(k)
        check(np.array_equal(x[:, 0], starts[:, j]) and np.array_equal(g[:, 0], credit[:, j]))
    return amount, {}


def cycles(rng):
    keys = rng.permutation(NAMES).tolist()
    for i in range(len(keys)):
        yield keys[i:] + keys[:i]


def benchmark():
    check_seals(
        "GUTEN-TIMING-PLAN",
        "GUTEN-TIMING-CODE",
        "GUTEN-TEST-ORDERS",
        "GUTEN-SELECTION",
        "GUTEN-DISPLAY",
        "GUTEN-WINDOWS",
    )
    plans = read("test")
    primary = json.loads(CHOICE.read_bytes())["plan"]
    s, f = case = PICKS[FORECASTS.index(primary)]
    check(case == ("mix", "wide"))
    rng = np.random.default_rng(SEED)
    bills = []
    clocks = []
    check(not (RESULTS / (PREFIX + "book.csv")).exists())
    for meta in catalog("test"):
        k = meta["book"]
        plan = plans[k]
        v = plan.starts[:, plan.methods.index(primary)].copy()
        t = clock()
        book = inputs(meta)
        shelf = Shelf.build(book.chunks)
        u = clock()
        z, info = load(meta)
        i = clock()
        terms = list(forecasts(restrict(z, "all"), shelf.n, s, f))
        formed = clock() - i
        n = len(terms)
        check(v.shape == (n, 3))
        for mode in NAMES:
            run(mode, shelf, terms[:1], v[:1])
        ref = None
        charges = {}
        payload = {}
        for rep, order in enumerate(cycles(rng)):
            for position, mode in enumerate(order):
                t0 = clock()
                result = run(mode, shelf, terms, v)
                wall = clock() - t0
                amount, parts = confirm(mode, result, shelf, plan, case)
                check(charges.setdefault(mode, amount) == amount)
                if parts:
                    check(not payload or payload == parts)
                    payload = parts
                diff = 0
                if mode in ("dense", "sparse"):
                    if ref is None:
                        ref = result
                    diff = compare_results(result, ref)
                    check(diff == 0)
                clocks.append(
                    dict(
                        book=k,
                        rep=rep,
                        position=position,
                        mode=mode,
                        asked=n,
                        seconds=wall,
                        locations=amount,
                        differences=diff,
                    )
                )
                del result
        atom_count = sum(len(a) for a, _ in terms)
        data = dict(
            book=k,
            asked=n,
            length=shelf.n,
            terms=atom_count,
            forecast_bytes=sum(a.nbytes + b.nbytes for a, b in terms),
            read=u - t,
            bank=i - u,
            form=formed,
            sparse=charges["sparse"],
            dense=charges["dense"],
            **payload,
        )
        bills.append(data)
        print(k, len(bills), shelf.n, round(formed, 4), data["dense"], data["sparse"], flush=True)
    write(PREFIX + "book", bills)
    write(PREFIX + "clock", clocks)


def summarize(bills, times):
    check(len(bills) == 60 and len(times) == len(bills) * TRIALS * len(NAMES))
    index = {r["book"]: r for r in bills}
    check(len(index) == len(bills))
    total = np.zeros((TRIALS, len(NAMES)))
    work = np.zeros(len(NAMES), "i8")
    visits = set()
    seen = set()
    for r in times:
        k = NAMES.index(r["mode"])
        i = int(r["rep"])
        j = int(r["position"])
        b = r["book"]
        check(0 <= i < TRIALS and 0 <= j < len(NAMES))
        check(int(index[b]["asked"]) == int(r["asked"]) == 30 and int(r["differences"]) == 0)
        check((b, k, i) not in visits and (b, k, j) not in seen)
        visits.add((b, k, i))
        seen.add((b, k, j))
        t = float(r["seconds"])
        check(np.isfinite(t) and t > 0)
        total[i, k] += t
        work[k] += int(r["locations"])
    mid = np.median(total, axis=0)
    check(not (work % TRIALS).any())
    work //= TRIALS
    for key in ("sparse", "dense"):
        check(work[NAMES.index(key)] == sum(int(r[key]) for r in bills))

    def sum_col(k):
        return sum(int(r[k]) for r in bills)

    check(sum_col("words") == 1800 * (48 + 112 + 224) and sum_col("addresses") == 1800 * 12)
    check(
        sum_col("dense") == 30 * sum(3 * (int(r["length"]) + 1) - (48 + 112 + 224) for r in bills)
    )
    z = NAMES.index("dense")
    for j, key in enumerate(NAMES):
        yield dict(
            mode=key,
            rounds=TRIALS,
            books=len(bills),
            questions=sum_col("asked"),
            length=sum_col("length"),
            phrases=sum_col("terms"),
            work=work[j],
            seconds=mid[j],
            fastest=total[:, j].min(),
            slowest=total[:, j].max(),
            ratio=mid[z] / mid[j] if key in STEPS else -1,
            visits=work[z] / work[j] if work[j] else -1,
            failed=0,
            bytes=sum_col("bytes"),
            addresses=sum_col("addresses"),
            pieces=sum_col("pieces"),
            arguments=sum_col("forecast_bytes"),
            formation=sum(float(r["form"]) for r in bills),
        )


def report(export):
    check_seals("GUTEN-TIMING-PLAN", "GUTEN-TIMING-CODE", "GUTEN-TIMES")
    data = list(summarize(records(PREFIX + "book"), records(PREFIX + "clock")))
    name = PREFIX + "summary"
    if export:
        check(not (RESULTS / (name + ".csv")).exists())
        write(name, data)
    print("verified", compare(records(name), data))


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in ("benchmark", "export", "verify"))
    if sys.argv[1] == "benchmark":
        benchmark()
    else:
        report(sys.argv[1] == "export")
