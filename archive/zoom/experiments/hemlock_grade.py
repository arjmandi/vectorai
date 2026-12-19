"""Recheck immutable reader decisions against the original answers and the human references."""

import sys
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from statistics import median

import numpy as np

from src.data import CACHE, squad
from src.hemlock import CONTROL, FILTERED, MODES, F, arithmetic, blocks, order
from src.pine_data import Book, receipt
from src.pine_score import choose
from src.poplar import MENU, layout
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .common import score, write

CLOCKS = ("seconds", "inputs", "field", "plan", "reader", "head", "join", "tail", "finish")


def select():
    logs = receipt("hemlock_tune_runs")
    total = {m: median(float(r["seconds"]) for r in logs if r["mode"] == m) for m in FILTERED}
    best = min(total, key=total.get)
    return dict(method=best, **total)


def choose_time():
    check_seals("HEMLOCK-PLAN", "HEMLOCK-GRADE", "HEMLOCK-PILOT", "HEMLOCK-TUNE")
    choice = select()
    print(choice, flush=True)
    write("hemlock_choice", [choice])


def readout(name, tag):
    (r,) = receipt(name + "_" + tag + "_reads")
    p = CACHE / name / (tag + ".npz")
    check(digest(p) == r["sha256"] and p.stat().st_size == int(r["size"]))
    with np.load(p) as f:
        return r, {k: f[k] for k in ("ask", "addr", "answer")}


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def scale(stage, choice, results, articles, records):
    pilot = stage == "pilot"
    split = "tune" if pilot else stage
    meta, got = readout("hemlock", stage)
    _, old = readout("poplar", split)
    book = Book.load(split)
    d = book.data
    source = squad(split)
    n = 128 if pilot else 2048
    for k in ("ask", "addr"):
        check(np.array_equal(got[k], old[k][:n]) and np.array_equal(got[k], getattr(d, k)[:n]))
    ask, doc = d.ask[:n], d.addr[:n]
    check(np.array_equal(source.labels[ask[::2]], doc[::2]) and (doc[::2] != doc[1::2]).all())
    pack = d.batch(np.arange(n))
    fixed = book.inputs(np.arange(n), pack)
    path = layout(pack, fixed, "heat", F)
    tags, cluster = np.unique(d.title[:n:2], return_inverse=True)
    sizes = np.bincount(cluster)
    truth = old["answer"]
    menu = list(blocks()[:1] if pilot else blocks())
    runs = receipt("hemlock_" + stage + "_runs")
    check(
        len(runs) == len(menu) * len(MODES) == len(got["answer"])
        and int(meta["rounds"]) == len(menu)
    )

    @lru_cache(maxsize=131072)
    def mark(i, a, b):
        src = d.passage
        start = src.ptr[doc[i]]
        u, v = src.slots[start + a, 0], src.slots[start + b - 1, 1]
        check(0 <= u < v <= len(source.docs[doc[i]]))
        return score(source.docs[doc[i]][u:v].strip(), source.refs[ask[i]])

    logs = defaultdict(list)
    noted = {}
    detail = {}
    for j, (r, a) in enumerate(zip(runs, got["answer"], strict=True)):
        block, slot = divmod(j, len(MODES))
        mode = menu[block][slot]
        check(
            r["mode"] == mode
            and int(r["block"]) == block
            and int(r["slot"]) == slot
            and int(r["n"]) == n
        )
        check(
            np.isfinite(a).all()
            and (a[:, 0] == 0).all()
            and np.array_equal(a[:, 1:3], np.rint(a[:, 1:3]))
        )
        check(
            (a[:, 1] >= 0).all()
            and (a[:, 2] <= pack.length).all()
            and (a[:, 2] > a[:, 1]).all()
            and (a[:, 2] - a[:, 1] <= 30).all()
        )
        pick = choose(a, doc)
        check(fingerprint(a) == r["answer"] and fingerprint(pick) == r["winner"])
        t = {k: float(r[k]) for k in CLOCKS}
        check(
            min(t.values()) >= 0
            and abs(
                t["seconds"] - sum(t[k] for k in ("inputs", "field", "plan", "reader", "finish"))
            )
            < 1.0e-7
            and t["reader"] >= t["head"] + t["join"] + t["tail"] - 1.0e-7
        )
        logs[mode].append(t)
        if mode in noted:
            check(
                noted[mode]
                == (r["answer"], r["mac"], r["widths"], r["groups"], r["forecasts"], r["support"])
            )
            continue
        noted[mode] = (
            r["answer"],
            r["mac"],
            r["widths"],
            r["groups"],
            r["forecasts"],
            r["support"],
        )
        ctrl = mode in CONTROL
        if not pilot:
            if ctrl:
                w = np.repeat(pack.bill[:, None], 3, axis=1)
                check(r["support"] == r["forecasts"] == "none")
            else:
                w = np.column_stack((pack.bill, path.first.sum(1), path.final.sum(1)))
                check(
                    r["forecasts"] == fingerprint(fixed)
                    and r["support"] == fingerprint(path.keep, path.first, path.early)
                )
                check(pack.surviving(path.keep, a).all())
            group = order(w, mode.startswith("sort"))
            check(
                r["widths"] == fingerprint(w)
                and r["groups"] == fingerprint(*group)
                and int(r["mac"]) == arithmetic(w, group, mode.endswith("_flat"))
            )
        teacher = (
            truth[0, int(mode == "adapted"), :n]
            if ctrl
            else truth[MENU.index(("heat", F, "both")), 1, :n]
        )
        prior = choose(teacher, doc)
        changed = (teacher[:, 1:3] != a[:, 1:3]).any(1)
        same = (teacher == a).all(1)
        reselected = pick != prior
        reply = reselected | changed[pick]
        if mode in ("original", "adapted", "same") and not pilot:
            check(same.all())
        gold = np.array([mark(i, int(a[i, 1]), int(a[i, 2])) for i in pick])
        correct = pick % 2 == 0
        totals = dict(
            source=correct, f1=gold[:, 1], em=gold[:, 0], switched=reselected, different=reply
        )
        values = {k: np.bincount(cluster, weights=v.astype(float)) for k, v in totals.items()}
        for p, num in enumerate(sizes):
            articles.append(
                dict(
                    stage=stage,
                    mode=mode,
                    article=p,
                    n=int(num),
                    **{k: z[p] for k, z in values.items()},
                )
            )
        records[stage, mode] = values
        detail[mode] = dict(
            n=n // 2,
            passes=len(menu),
            mac=int(r["mac"]),
            exact=int(same.sum()),
            span=int(changed.sum()),
            swapped=int(reselected.sum()),
            reply=int(reply.sum()),
            delta=float(np.abs(teacher[:, 3:] - a[:, 3:]).max()),
            source=float(correct.mean()),
            f1=float(gold[:, 1].mean()),
            em=float(gold[:, 0].mean()),
            primary=int(mode == choice),
            setup=0.0 if ctrl else float(meta["selector"]) + float(meta["memory"]),
        )
    times = {m: median(t["seconds"] for t in v) for m, v in logs.items()}
    competitor = min(CONTROL, key=times.get)
    original = detail["original"]
    for mode in MODES:
        timing = {k: median(t[k] for t in logs[mode]) for k in CLOCKS}
        seconds = timing["seconds"]
        x = detail[mode]
        quality = int(x["source"] >= original["source"] - 0.01 and x["f1"] >= original["f1"] - 0.01)
        speed = times[competitor] / seconds
        prices = [z["seconds"] for z in logs[mode]]
        results.append(
            dict(
                stage=stage,
                mode=mode,
                **x,
                **timing,
                lo=min(prices),
                hi=max(prices),
                fastest=competitor,
                speed=speed,
                prior_speed=times["original"] / seconds,
                adapter_speed=times["adapted"] / seconds,
                quality=quality,
                pass_both=int(quality and speed >= 2),
            )
        )
        print(stage, mode, seconds, speed, x["span"], x["reply"], x["f1"], flush=True)
    return sizes


def paired(stage, records, sizes, choice):
    seed = 71438 + int(stage == "check")
    rng = np.random.default_rng(seed)
    n = len(sizes)
    mult = rng.multinomial(n, [1 / n] * n, size=10000)
    denom = mult @ sizes
    for mode in FILTERED:
        for alt in ("original", "adapted"):
            row = dict(
                stage=stage,
                mode=mode,
                other=alt,
                primary=int(mode == choice and stage == "check" and alt == "original"),
                seed=seed,
            )
            for k in ("source", "f1", "em"):
                diff = records[stage, mode][k] - records[stage, alt][k]
                row[k] = float(diff.sum() / sizes.sum())
                row["lo_" + k], row["hi_" + k] = np.quantile((mult @ diff) / denom, [0.025, 0.975])
            yield row


def main(checking):
    check_seals(
        "HEMLOCK-PLAN",
        "HEMLOCK-CORE",
        "HEMLOCK-DEVICE",
        "HEMLOCK-RUN",
        "HEMLOCK-GRADE",
        "HEMLOCK-CHOICE",
        "HEMLOCK-PILOT",
        "HEMLOCK-TUNE",
        "HEMLOCK-CHECK",
        "POPLAR-TUNE",
        "POPLAR-CHECK",
        "POPLAR-CORE",
        "SEQUOIA-COUNTS",
    )
    (choice,) = receipt("hemlock_choice")
    check(choice == {k: str(v) for k, v in select().items()})
    results, articles, comparisons, records = [], [], [], {}
    for stage in ("pilot", "tune", "check"):
        sizes = scale(stage, choice["method"], results, articles, records)
        if stage != "pilot":
            comparisons.extend(paired(stage, records, sizes, choice["method"]))
    for key, collection in (("summary", results), ("articles", articles), ("paired", comparisons)):
        name = "hemlock_" + key
        if checking:
            check(receipt(name) == [{k: str(v) for k, v in t.items()} for t in collection])
        else:
            write(name, collection)
        print(name, len(collection), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        choose_time()
    else:
        main({"export": False, "verify": True}[sys.argv[1]])
