"""Independent exact references, same opening inputs and end-to-end correction costs."""

import sys
from time import perf_counter

import numpy as np

from src.beacon import require
from src.dice import CAP, TOTAL
from src.dice_scale import SEPARATIONS, SIZES, create, design
from src.dice_trial import adaptive, full
from src.duel import collect, plans
from src.halo import TIMES
from src.native import extension
from src.velocity_store import check_seals

from .common import write
from .dice_trial import data, file
from .nearby_data import file_digest
from .reader_replay import records

REPEATS = 3
SCALE = ("adi_3", "adi_6", "dense")


def timed(w, p, m, short, ref, repeats):
    elapsed = []
    log = None
    for _ in range(repeats):
        start = perf_counter()
        ans, stats = collect(w, p, m, short)
        elapsed.append(perf_counter() - start)
        require(np.array_equal(ans, ref), "Response disagreement")
        if log is not None:
            require(log == stats, "Different work")
        log = stats
    return dict(**log, repeats=repeats, seconds=float(np.median(elapsed)), minimum=min(elapsed))


def trial():
    x, p, _, _ = data()
    bank = plans(CAP)
    ops = extension("dice")
    small, y = ops.tickets(x[: p[64]].astype(float), p[:65], CAP, 1.0)
    for m in bank.values():
        collect(small, p[:65], m)
    rng = np.random.default_rng(744103)
    table = []
    base = []
    for t, stamp in zip(TIMES, records("dice_trial"), strict=True):
        times = []
        for _ in range(REPEATS):
            start = perf_counter()
            w, tv = ops.tickets(x.astype(float), p, CAP, t)
            times.append(perf_counter() - start)
        require(
            float(stamp["strength"]) == t
            and file_digest(file(t)) == stamp["sha"]
            and abs(float(stamp["tv_max"]) - tv.max()) < 1e-14,
            "Different posterior",
        )
        full_result, stats = full(w, p, REPEATS)
        ref = full_result[:, :2]
        with np.load(file(t), allow_pickle=False) as earlier:
            require(np.array_equal(ref, earlier["exact"]), "Different all-action optimum")
        costs = []
        for _ in range(REPEATS):
            start = perf_counter()
            same, bill = adaptive(w, p, bank, "6:exact")
            costs.append(perf_counter() - start)
            require(np.array_equal(ref, same), "Changed earlier method")
        ticket = float(np.median(times))
        base.append(
            dict(
                strength=t,
                n=len(ref),
                tickets=ticket,
                units=TOTAL,
                previous=float(np.median(costs)),
                fallback=bill["exact"],
                exact=stats["seconds"],
            )
        )
        methods = [(k, short) for k in bank for short in (False, True)]
        rng.shuffle(methods)
        for k, short in methods:
            a = timed(w, p, bank[k], short, ref, REPEATS)
            table.append(
                dict(strength=t, method=k, guard=int(short), **a, total=a["seconds"] + ticket)
            )
            print(
                t,
                k,
                short,
                a["shortcut"],
                a["repair"],
                a["contenders"],
                round(a["seconds"], 4),
                flush=True,
            )
        del w
    write("duel_baseline", base)
    write("duel_trial", table)


def stress():
    rows = []
    for n, k in SIZES:
        bank = plans(k)
        for case in SEPARATIONS:
            d = design(n, k, case)
            w, p = create(d)
            ref = np.array([[d["second"], d["second"] + d["length"]]])
            for name in SCALE:
                t = timed(w, p, bank[name], False, ref, 3 if n * k < 3000000 else 1)
                row = dict(n=n, k=k, case=case, method=name, **t)
                rows.append(row)
                print(
                    n,
                    k,
                    case,
                    name,
                    t["contenders"],
                    t["entries"],
                    round(t["seconds"], 5),
                    flush=True,
                )
            del w
    write("duel_scale", rows)


def check(z):
    n, cut, x, win, r, cont = [
        int(z[k]) for k in ("questions", "shortcut", "projected", "leaders", "repair", "contenders")
    ]
    require(
        n == cut + x == cut + win + r
        and r * 2 <= cont
        and float(z["seconds"]) >= float(z["minimum"]) > 0
        and (r == 0) == (int(z["entries"]) == 0)
        and (cut == 0 or int(z["guard"]) == 1),
        "Wrong invoice",
    )


def replay():
    cases = records("duel_trial")
    baseline = records("duel_baseline")
    require(len(cases) == 72 and len(baseline) == 3, "Missing cases")
    for t, b in zip(TIMES, baseline, strict=True):
        c = [r for r in cases if float(r["strength"]) == t]
        require(
            float(b["strength"]) == t
            and int(b["n"]) == 3072
            and {(z["method"], int(z["guard"])) for z in c}
            == {(k, v) for k in plans(CAP) for v in range(2)},
            "Missing comparison",
        )
        for r in c:
            check(r)
            require(
                abs(float(r["total"]) - float(r["seconds"]) - float(b["tickets"])) < 1e-12
                and int(r["questions"]) == 3072,
                "Different total",
            )
        primary = next(z for z in c if z["method"] == "adi_3" and z["guard"] == "1")
        best = min(
            [z for z in c if z["method"] in ("coverage", "dense")], key=lambda z: float(z["total"])
        )
        direct = min(float(best["total"]), float(b["exact"]) + float(b["tickets"]))
        print(
            "strength",
            t,
            "best direct",
            best["method"],
            best["guard"],
            "ratio",
            round(direct / float(primary["total"]), 4),
        )
    scale = records("duel_scale")
    for z, setting in zip(
        scale, ((n, k, c, m) for n, k in SIZES for c in SEPARATIONS for m in SCALE), strict=True
    ):
        check(z)
        require(
            (int(z["n"]), int(z["k"]), z["case"], z["method"]) == setting
            and int(z["questions"]) == 1,
            "Missing stress scores",
        )
    print("verified", len(cases), len(scale), "bills")


if __name__ == "__main__":
    check_seals(
        "DUEL-PLAN",
        "DUEL-CODE",
        "DICE-PLAN",
        "DICE-NUMERIC",
        "DICE-TRIAL-CODE",
        "DICE-TRIAL",
        "DICE-SCALE-CODE",
        "DICE-SCALE",
    )
    if sys.argv[1:] == ["export"]:
        trial()
        stress()
    else:
        require(not sys.argv[1:], "Use export or no arguments")
    replay()
