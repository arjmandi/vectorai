"""Recheck every physical support on the earlier five book contrasts."""

import sys
from collections import Counter, defaultdict
from time import perf_counter as clock

import numpy as np

from src.azalea_display import atoms, decode, policy_names
from src.crocus import CAP, UNITS, actual, minimum, valid
from src.velocity_store import check_seals
from src.voice_encoder import digest
from src.zinnia import MENUS, NAMES, Planner, atom_list

from .anemone_book import methods, physical
from .azalea_display import restore
from .azalea_inputs import HOME
from .azalea_predict import fetch
from .common import write
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab


def run(frames, prior, ask):
    times = {}
    # Charge each full-menu decision with its own planner. Share only the diagnostic replays.
    trials = {}
    for h, u in enumerate(UNITS):
        start = clock()
        plan = Planner(frames, prior)
        visit, stats = plan.run("full", h, ask)
        times["full_" + u] = clock() - start
        times["nodes_" + u] = plan.computed
        times["choices_" + u] = plan.queries
        trials["full_" + u] = visit, stats
    start = clock()
    p = Planner(frames, prior)
    results = {}
    for mode in MENUS:
        for h, u in enumerate(UNITS):
            name = mode + "_" + u
            results[name] = p.run(mode, h, ask)
            if name in trials:
                valid(results[name] == trials[name])
    times["diagnostics"] = clock() - start
    valid(tuple(results) == NAMES)
    return results, times


def visit(m, r, reference, records, read, base, limits):
    chosen, policies = methods()
    names = policy_names(chosen)
    subset = {chosen}.union(*policies.values())
    paths = {(i, k): p for i, j, k, p in decode(restore(m, r), names) if k in subset}
    shelf, marks, task = targets(m, reference)
    groups = defaultdict(Counter)
    maxima = Counter()
    times = defaultdict(Counter)
    low = defaultdict(Counter)
    for i, spans in enumerate(task.spans):
        truth = tuple((a, b) for a, b, p in spans)
        frames = {}
        hits = {}
        for name in sorted(subset):
            frames[name], hits[name] = physical(shelf, marks[i], truth, paths[i, name])
            valid(np.array_equal(hits[name], records[i, names.index(name)]))
        t = clock()
        prior = atom_list(*atoms(read, i, chosen.split("__")[0]))
        prep = clock() - t
        for alt, stops in policies.items():
            pair = tuple(frames[chosen] + [frames[n][h] for h, n in enumerate(stops)])
            trials, charges = run(pair, prior, lambda q, truth=truth: actual(truth, q))
            times[alt].update(charges)
            times[alt]["prepare"] += prep
            times[alt]["atoms"] += len(prior)
            delta = tuple(hits[chosen][h] - hits[n][h] for h, n in enumerate(stops))
            best = minimum(pair, truth, delta, CAP)
            low[alt].update(dict(zip(UNITS, best, strict=True)))
            for key, (v, stats) in trials.items():
                valid(v.delta == delta and v.peak <= CAP)
                valid(all(a <= b for a, b in zip(best, v.prices, strict=True)))
                maxima[alt, key] = max(maxima[alt, key], v.peak)
                g = groups[alt, key]
                g.update(
                    n=1,
                    calls=v.count,
                    words=v.words,
                    blend=v.prices[2],
                    pieces=v.pieces,
                    repeated=v.repeated,
                    adjusted=int(bool(stats["changes"])),
                    unsupported=int(bool(stats["off"])),
                    **stats,
                )
                for j, u in enumerate(UNITS):
                    g["equal_" + u] += int(best[j] == v.prices[j])
    book = int(m["book"])
    for alt in policies:
        for u in UNITS:
            v = groups[alt, "screen_" + u]
            b = base[book, alt, "adaptive_" + u]
            valid(all(v[t] == int(b[t]) for t in ("calls", "words", "pieces", "repeated", "n")))
            valid(low[alt][u] == int(limits[book, alt][u]))
    return (
        [
            dict(book=book, method=a, policy=k, peak=maxima[a, k], **v)
            for (a, k), v in groups.items()
        ],
        [dict(book=book, method=a, **v) for a, v in times.items()],
    )


def main(action):
    check_seals(
        "ZINNIA-PLAN",
        "ZINNIA-CORE",
        "ZINNIA-EXACT",
        "ZINNIA-BOOK-CODE",
        "CROCUS-OBSERVED",
        "CROCUS-CORE",
        "CROCUS-ORDER-CODE",
        "CROCUS-BOOK-CODE",
        "VIOLET-CORE",
        "ASTER-CORE",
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
    base = {(int(t["book"]), t["method"], t["policy"]): t for t in tab("crocus_books")}
    limits = {(int(t["book"]), t["method"]): t for t in tab("crocus_bounds")}
    reference = labels("test")
    f = HOME / "test-scores.npz"
    valid(digest(f) == tab("azalea_test_record")[0]["sha"])
    with np.load(f) as z:
        books = z["books"]
        hits = z["hits"]
        valid(np.array_equal(z["names"], policy_names(methods()[0])))
    rows = []
    elapsed = []
    for j, (m, r, a) in enumerate(
        zip(catalog("test"), tab("azalea_test_displays"), tab("azalea_test_spans"), strict=True)
    ):
        valid(int(m["book"]) == int(books[j]) and r["forecast"] == a["sha"])
        now = clock()
        t, u = visit(m, r, reference, hits[j], fetch(m, a), base, limits)
        rows.extend(t)
        elapsed.extend(u)
        print(j + 1, m["book"], len(rows), round(clock() - now, 3), flush=True)
    valid(len(rows) == 60 * 5 * len(NAMES))
    if action == "export":
        write("zinnia_books", rows)
        write("zinnia_times", elapsed)
    for a, b in zip(tab("zinnia_books"), rows, strict=True):
        valid(a == {k: str(v) for k, v in b.items()})
    print("verified", action, len(rows), len(elapsed))


if __name__ == "__main__":
    main(sys.argv[1])
