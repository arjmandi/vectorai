"""Reprice the very same ASTER comparisons using a frozen evidence forecast."""

import sys
from collections import Counter, defaultdict
from time import perf_counter as clock

import numpy as np

from src.anemone import inside, valid
from src.aster import Labels
from src.azalea_display import atoms, decode, policy_names
from src.velocity_store import check_seals
from src.violet import FIXED, PRICES, Reader, payment, signatures
from src.voice_encoder import digest

from .anemone_book import methods, physical
from .aster_book import SEED as ORDER_SEED
from .azalea_display import restore
from .azalea_inputs import HOME
from .azalea_predict import fetch
from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab

SEED = 554319
DRAWS = 10000


def compare(pair, x, w, truth, delta, seed):
    def ask(r):
        return any(inside(y, r) for y in truth)

    start = clock()
    v = Labels.make(pair)
    t = clock()
    mass = signatures(v.runs, x, w)
    construct = clock() - start
    bare = t - start
    tic = clock()
    base = Reader(v, mass, seed)
    ordering = clock() - tic
    fixed = {}
    total = {}
    for k in FIXED:
        base.work.clear()
        start = clock()
        ans, selected = base.execute((0, 0), k, ask)
        words = sum(base.length[i] for i in selected)
        elapsed = clock() - start
        valid(ans == delta)
        fixed[k] = (len(selected), words, elapsed)
        total[k] = selected
    actual = sum(1 << j for j, y in enumerate(v.runs) if ask(y))
    outside = int(actual not in mass)
    stats = []
    for unit, price in PRICES.items():
        start = clock()
        r = Reader(v, mass, seed)
        ref, leader, n = r.direct((0, 0), price)
        valid(n == sum(mass.values()))
        chosen_time = clock() - start
        tick = clock()
        plan = Reader(v, mass, seed)
        result = plan.run(unit, ask)
        duration = clock() - tick
        valid(result.delta == delta and ref == result.base)
        valid(not result.exhausted or outside)
        prior = r.totals((0, 0))[1]

        def row(
            method,
            num,
            words,
            elapsed,
            budget,
            order="none",
            fallback=0,
            tail=0,
            queries=0,
            price=price,
            n=n,
            result=result,
            leader=leader,
        ):
            return dict(
                n=1,
                calls=num,
                words=words,
                bill=payment((num, words), price),
                predicted=budget / n,
                alternatives=len(mass),
                outside=outside,
                exhausted=fallback,
                extra=tail,
                states=queries,
                conditional=int(order != "none" and result.probes != total[order]),
                hits=sum(
                    ask(v.runs[j]) for j in (result.probes if method == "roll" else total[order])
                ),
                favorable=int(payment((num, words), price) < payment(fixed[leader][:2], price)),
                adverse=int(payment((num, words), price) > payment(fixed[leader][:2], price)),
            ), elapsed

        for k in FIXED:
            num, words, elapsed = fixed[k]
            timing = elapsed + (bare if k in FIXED[:4] else construct + ordering)
            stats.append(((unit, k), *row(k, num, words, timing, payment(prior[k], price), k)))
        num, words, elapsed = fixed[leader]
        stats.append(
            (
                (unit, "choice"),
                *row("choice", num, words, construct + chosen_time + elapsed, ref, leader),
            )
        )
        stats.append(
            (
                (unit, "roll"),
                *row(
                    "roll",
                    len(result.probes),
                    result.words,
                    construct + duration,
                    result.forecast,
                    leader,
                    int(result.exhausted),
                    result.rest,
                    result.branch,
                ),
            )
        )
    return stats


def visit(m, r, reference, record, forecast):
    chosen, policies = methods()
    names = policy_names(chosen)
    subset = {chosen}.union(*policies.values())
    paths = {(i, k): p for i, j, k, p in decode(restore(m, r), names) if k in subset}
    shelf, marks, task = targets(m, reference)
    counts = defaultdict(Counter)
    timing = Counter()
    for i, spans in enumerate(task.spans):
        truth = tuple((a, b) for a, b, p in spans)
        frames = {}
        hits = {}
        for name in sorted(subset):
            frames[name], hits[name] = physical(shelf, marks[i], truth, paths[i, name])
            valid(np.array_equal(hits[name], record[i, names.index(name)]))
        t = clock()
        loc, w = atoms(forecast, i, chosen.split("__")[0])
        assemble = clock() - t
        for alternative, stops in policies.items():
            pair = tuple(frames[chosen] + [frames[n][j] for j, n in enumerate(stops)])
            delta = tuple(hits[chosen][j] - hits[n][j] for j, n in enumerate(stops))
            for (unit, policy), row, elapsed in compare(
                pair, loc, w, truth, delta, ORDER_SEED + int(m["book"]) * 30 + i
            ):
                key = (alternative, unit, policy)
                counts[key].update(row)
                timing[key] += elapsed + (0 if policy in FIXED[:4] else assemble)
    rows = [
        dict(book=m["book"], method=alt, unit=u, policy=p, **v) for (alt, u, p), v in counts.items()
    ]
    times = [
        dict(book=m["book"], method=alt, unit=u, policy=p, seconds=v)
        for (alt, u, p), v in timing.items()
    ]
    return rows, times


def aggregate(rows):
    early = {(r["book"], r["method"]): r for r in tab("aster_books") if r["prior"] == "none"}
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["unit"], r["policy"]].append(r)
        if r["policy"] in FIXED[:4]:
            old = early[r["book"], r["method"]]
            valid(
                r["calls"] == int(old[r["policy"]])
                and r["words"] == int(old[r["policy"] + "_words"])
            )
    p = np.random.default_rng(SEED).multinomial(60, np.full(60, 1 / 60), DRAWS)
    result = []
    for (alt, unit, k), v in groups.items():
        books = [r["book"] for r in v]
        valid(len(set(books)) == len(v) == 60 and sum(r["n"] for r in v) == 1800)

        def arr(policy, key, alt=alt, unit=unit, books=books):
            data = groups[alt, unit, policy]
            valid([r["book"] for r in data] == books)
            return np.array([r[key] for r in data], dtype="d")

        def total(key, k=k, arr=arr):
            return int(arr(k, key).sum())

        controls = (*FIXED, "choice")
        y = np.column_stack([arr(j, "bill") for j in controls])
        bill = arr(k, "bill")
        aa = (p @ y).min(1)
        own = p @ bill
        lo, hi = np.quantile((aa - own) / 1800, [0.025, 0.975])
        j = y.sum(0).argmin()
        best = y.sum(0)[j]
        info = {}
        for name, columns in (("earlier", y[:, :4]), ("pick", y[:, -1:])):
            difference = (p @ columns).min(1) - own
            lower, upper = np.quantile(difference / 1800, [0.025, 0.975])
            info.update({name: int(columns.sum(0).min()), name + "_lo": lower, name + "_hi": upper})
        result.append(
            dict(
                method=alt,
                unit=unit,
                policy=k,
                questions=total("n"),
                calls=total("calls"),
                words=total("words"),
                bill=total("bill"),
                predicted=arr(k, "predicted").sum(),
                order=controls[j],
                best=int(best),
                ratio=best / bill.sum(),
                delta=(best - bill.sum()) / 1800,
                lo=lo,
                hi=hi,
                **info,
                alternatives=total("alternatives"),
                outside=total("outside"),
                exhausted=total("exhausted"),
                extra=total("extra"),
                states=total("states"),
                hits=total("hits"),
                changed=total("conditional"),
                improved=total("favorable"),
                worse=total("adverse"),
                restricted=sum(int(early[x, alt]["limited"]) for x in books),
                unrestricted=sum(int(early[x, alt]["exact"]) for x in books),
                draws=DRAWS,
                seed=SEED,
            )
        )
    return result


def main(action):
    check_seals(
        "VIOLET-PLAN",
        "VIOLET-CORE",
        "VIOLET-EXACT",
        "VIOLET-REPORT",
        "ASTER-PLAN",
        "ASTER-CORE",
        "ASTER-OUTPUT",
        "ASTER-REPORT",
        "ANEMONE-CORE",
        "ANEMONE-EFFECT",
        "AZALEA-SELECTED",
        "AZALEA-TEST-SPANS",
        "AZALEA-FORECAST-CODE",
        "AZALEA-TEST-DISPLAYS",
        "AZALEA-GRADED",
        "AZALEA-DISPLAY-CODE",
        "AZALEA-RESULTS",
        "GUTEN-MATCH",
    )
    reference = labels("test")
    f = HOME / "test-scores.npz"
    valid(digest(f) == tab("azalea_test_record")[0]["sha"])
    with np.load(f) as z:
        books = z["books"]
        hits = z["hits"]
        valid(np.array_equal(z["names"], policy_names(methods()[0])))
    rows = []
    times = []
    for j, (m, r, a) in enumerate(
        zip(catalog("test"), tab("azalea_test_displays"), tab("azalea_test_spans"), strict=True)
    ):
        valid(int(m["book"]) == int(books[j]) and r["forecast"] == a["sha"])
        now = clock()
        tally, elapsed = visit(m, r, reference, hits[j], fetch(m, a))
        rows.extend(tally)
        times.extend(elapsed)
        print(j + 1, m["book"], len(rows), round(clock() - now, 3), flush=True)
    for name, y in (("books", rows), ("summary", aggregate(rows))):
        tag = "violet_" + name
        if action == "export":
            write(tag, y)
        valid(tab(tag) == [{k: str(v) for k, v in x.items()} for x in y])
    if action == "export":
        write("violet_times", times)
    print("verified", len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
