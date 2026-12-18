"""Repeat all book contrasts with one bit per query, using all six visible screens."""

import sys
from collections import Counter, defaultdict
from time import perf_counter as clock

import numpy as np

from src.azalea_display import atoms, decode, policy_names
from src.crocus import CAP, UNITS, actual, minimum, valid
from src.crocus_orders import NAMES, ORD_ID, ORDERS, OUTCOMES, Six, forecast, signature
from src.data import RESULTS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .anemone_book import methods, physical
from .aster_book import SEED
from .azalea_display import restore
from .azalea_inputs import HOME
from .azalea_predict import fetch
from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab

FILE = RESULTS / "crocus_permutations.npz"


def charged(frames, loc, w, ask, seed):
    started = clock()
    weights = forecast(frames, loc, w)
    priors = clock() - started
    tic = clock()
    reader = Six(frames, weights)
    init = clock() - tic
    tic = clock()
    order = reader.static(seed)
    setup = clock() - tic
    tic = clock()
    plans = reader.before()
    fixed = clock() - tic
    tic = clock()
    reader.optimal(False)
    adaptive = clock() - tic
    tic = clock()
    reader.optimal(True)
    uniform = clock() - tic
    plans = reader.plans()
    expected = {}
    for key, (a, _b, first) in plans.items():
        if key.startswith("ordered_"):
            order[key] = first
        expected[key] = a / (len(reader.worlds) if key.startswith("uniform_") else reader.total)
    elapsed = Counter()
    outcomes = {}
    for name in NAMES:
        tic = clock()
        outcomes[name] = reader.run(name, ask, order.get(name))
        elapsed[name] = clock() - tic
    times = dict(
        prior=priors,
        init=init,
        orders=setup,
        static=fixed,
        adaptive=adaptive,
        uniform=uniform,
        trials=sum(elapsed.values()),
    )
    return reader, order, expected, outcomes, times


def compare(frames, loc, w, truth, delta, seed):
    # The paid procedure above sees no distribution of actual hits, even if it is wrong.
    reader, orders, expected, outcomes, times = charged(
        frames, loc, w, lambda probe: actual(truth, probe), seed
    )
    t = clock()
    z = signature(frames, truth)
    valid(OUTCOMES[z] == delta)
    static = reader.retrospective(z)
    limited = minimum(frames, truth, delta, CAP)
    relaxed = minimum(frames, truth, delta, None)
    valid(all(a <= b for a, b in zip(relaxed, limited, strict=True)))
    valid(
        (static[:, 0] >= limited[0]).all()
        and (static[:, 1] >= limited[1]).all()
        and (static @ [64, 1] >= limited[2]).all()
    )
    rows = {}
    for p, outcome in outcomes.items():
        valid(outcome.peak <= CAP and outcome.delta == delta)
        valid(all(b >= a for a, b in zip(limited, outcome.prices, strict=True)))
        if p in orders:
            valid(tuple(static[ORD_ID[orders[p]]]) == outcome.prices[:2])
        rows[p] = dict(
            n=1,
            calls=outcome.count,
            words=outcome.words,
            blend=outcome.prices[2],
            peak=outcome.peak,
            pieces=outcome.pieces,
            repeated=outcome.repeated,
            predicted=expected.get(p, 0.0),
            **{
                "equal_" + k: int(v == best)
                for k, v, best in zip(UNITS, outcome.prices, limited, strict=True)
            },
        )
    bounds = dict(
        n=1,
        supports=len(reader.worlds),
        outside=int(z not in reader.mass),
        positive=sum(x == 1 for x in delta),
        negative=sum(x == -1 for x in delta),
        free=int(limited[0] == 0),
        different=int(any(delta)),
        observed=len(reader.mass),
        **dict(zip(UNITS, limited, strict=True)),
        **{"unlimited_" + k: v for k, v in zip(UNITS, relaxed, strict=True)},
    )
    times["audit"] = clock() - t
    return rows, bounds, times, static


def visit(m, r, reference, records, read):
    chosen, policies = methods()
    names = policy_names(chosen)
    subset = {chosen}.union(*policies.values())
    paths = {(i, k): p for i, j, k, p in decode(restore(m, r), names) if k in subset}
    shelf, marks, task = targets(m, reference)
    groups = defaultdict(Counter)
    maxima = Counter()
    bounds = defaultdict(Counter)
    times = defaultdict(Counter)
    static = np.zeros((len(policies), len(ORDERS), 2), "i")
    for i, spans in enumerate(task.spans):
        truth = tuple((a, b) for a, b, p in spans)
        frames = {}
        hits = {}
        for name in sorted(subset):
            frames[name], hits[name] = physical(shelf, marks[i], truth, paths[i, name])
            valid(np.array_equal(hits[name], records[i, names.index(name)]))
        t = clock()
        loc, w = atoms(read, i, chosen.split("__")[0])
        assembly = clock() - t
        for j, (alt, stops) in enumerate(policies.items()):
            pair = tuple(frames[chosen] + [frames[n][h] for h, n in enumerate(stops)])
            delta = tuple(hits[chosen][h] - hits[n][h] for h, n in enumerate(stops))
            rows, lower, elapsed, table = compare(
                pair, loc, w, truth, delta, SEED + int(m["book"]) * 30 + i
            )
            bounds[alt].update(lower)
            times[alt].update(elapsed)
            times[alt]["assemble"] += assembly
            static[j] += table
            for key, summary in rows.items():
                peak = summary.pop("peak")
                idx = (alt, key)
                maxima[idx] = max(maxima[idx], peak)
                groups[idx].update(summary)
    return (
        [
            dict(book=m["book"], method=alt, policy=k, peak=maxima[alt, k], **v)
            for (alt, k), v in groups.items()
        ],
        [dict(book=m["book"], method=a, **v) for a, v in bounds.items()],
        [dict(book=m["book"], method=a, **v) for a, v in times.items()],
        static,
    )


def main(action):
    check_seals(
        "CROCUS-PLAN",
        "CROCUS-CORE",
        "CROCUS-EXACT",
        "CROCUS-ORDERS-PLAN",
        "CROCUS-ORDER-CODE",
        "CROCUS-BOOK-CODE",
        "VIOLET-OUTPUT",
        "VIOLET-REPORT",
        "VIOLET-CORE",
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
    valid(action in ("export", "verify"))
    reference = labels("test")
    f = HOME / "test-scores.npz"
    valid(digest(f) == tab("azalea_test_record")[0]["sha"])
    with np.load(f) as z:
        books = z["books"]
        hits = z["hits"]
        valid(np.array_equal(z["names"], policy_names(methods()[0])))
    rows = []
    lower = []
    elapsed = []
    permutations = []
    for j, (m, r, a) in enumerate(
        zip(catalog("test"), tab("azalea_test_displays"), tab("azalea_test_spans"), strict=True)
    ):
        valid(int(m["book"]) == int(books[j]) and r["forecast"] == a["sha"])
        now = clock()
        t, b, u, p = visit(m, r, reference, hits[j], fetch(m, a))
        rows.extend(t)
        lower.extend(b)
        elapsed.extend(u)
        permutations.append(p)
        print(j + 1, m["book"], len(rows), round(clock() - now, 3), flush=True)
    pack = dict(
        books=books,
        cost=np.stack(permutations),
        methods=np.array(list(methods()[1])),
        order=np.asarray(ORDERS, dtype="i1"),
    )
    valid(pack["cost"].shape == (60, 5, 720, 2))
    if action == "export":
        np.savez_compressed(FILE, **pack)
    with np.load(FILE) as z:
        for k, v in pack.items():
            valid(np.array_equal(z[k], v))
    for k, data in (("books", rows), ("bounds", lower), ("times", elapsed)):
        name = "crocus_" + k
        if action == "export":
            write(name, data)
        if k != "times":
            for a, b in zip(tab(name), data, strict=True):
                valid(a.keys() == b.keys())
                for key, val in b.items():
                    valid(
                        a[key] == str(val)
                        or (key == "predicted" and abs(float(a[key]) - val) < 1e-7)
                    )
    print("verified", action, len(rows), len(lower))


if __name__ == "__main__":
    main(sys.argv[1])
