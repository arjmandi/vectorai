"""Replay old literal screens, forgetting only the locations used to evaluate them."""

import sys
from collections import Counter, defaultdict

import numpy as np

from src.anemone import inside, valid
from src.anemone_effect import LEVELS, compare
from src.anemone_many import Grid, Partial
from src.azalea_display import decode, policy_names
from src.azalea_scope import Guard
from src.gardenia_read import geometry
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_display import restore, selection
from .azalea_inputs import HOME
from .common import write
from .guten_capture import load
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab

CELLS = (1, 2, 4, 8, 16, 32, 64, 0)
SEED = 45807914
TRIALS = 10000


def methods():
    chosen = selection("test")
    valid(chosen == "joint_exact_100_50__coupled")
    earlier = tab("azalea_paired")
    leaders = []
    for level in LEVELS[:3]:
        (pair,) = (r for r in earlier if r["against"] == "pooled" and r["level"] == level)
        valid(pair["subject"] == chosen and int(pair["methods"]) == 409)
        leaders.append(pair["policy"])
    return chosen, dict(
        ordinary=("direct_exact_100_50__coupled",) * 3,
        previous=("prior__coupled",) * 3,
        unprotected=("unprotected",) * 3,
        independent=("joint_exact_100_50__independent",) * 3,
        leaders=tuple(leaders),
    )


def physical(shelf, mark, spans, path):
    views = []
    scores = []
    for runs in path:
        raw = [(int(u), int(v), text) for a, b in runs for j, u, v, text in shelf.window(a, b)]
        z = tuple((a, b) for a, b, t in raw)
        grade = bool(mark.target and any(mark.target in t.lower() for a, b, t in raw))
        valid(grade == any(inside(h, w) for w in z for h in spans))
        views.append(z)
        scores.append(int(grade))
    return views, scores


def visit(m, r, reference, record):
    chosen, policies = methods()
    names = policy_names(chosen)
    subset = {chosen}.union(*policies.values())
    paths = {(i, k): p for i, j, k, p in decode(restore(m, r), names) if k in subset}
    shelf, marks, task = targets(m, reference)
    z = geometry(shelf, Guard.from_shelf(shelf), load(m)[1])
    grids = {str(w or "passage"): Grid(tuple(shelf.ptr.tolist()), w) for w in CELLS}
    prices = {name: grid.cost() for name, grid in grids.items()}
    counters = defaultdict(Counter)
    measurements = defaultdict(Counter)
    for i, spans in enumerate(task.spans):
        truth = tuple((a, b) for a, b, p in spans)
        probes = tuple(map(tuple, z["intervals"][z["ptr"][i] : z["ptr"][i + 1]].tolist()))
        bits = tuple(any(inside(x, w) for x in truth) for w in probes)
        specs = {name: grid.complete(truth) for name, grid in grids.items()}
        specs["partial"] = Partial.from_bits(probes, bits)
        prices["partial"] = (len(set(k for p in probes for k in p)), len(probes))
        for kind, spec in specs.items():
            first, total = prices[kind]
            measurements[kind].update(
                dict(
                    questions=1,
                    words=shelf.n,
                    cells_or_endpoints=first,
                    queries=total,
                    yes=int(bool(spec.hit)),
                    repeats=int(len(spans) > 1),
                    absent=int(not spans),
                    ambiguity=int(bool(spans) and not spec.hit),
                    positives=len(spec.hit),
                )
            )
        frames = {}
        hits = {}
        for name in sorted(subset):
            frames[name], hits[name] = physical(shelf, marks[i], truth, paths[i, name])
            valid(np.array_equal(hits[name], record[i, names.index(name)]))
        for alternative, stops in policies.items():
            pair = tuple(frames[chosen] + [frames[n][j] for j, n in enumerate(stops)])
            order = hits[chosen] + [hits[n][j] for j, n in enumerate(stops)]
            actual = sum(v << j for j, v in enumerate(order))
            for kind, spec in specs.items():
                for (mode, k), v in compare(spec, pair, actual, len(spans) > 1):
                    counters[alternative, kind, mode, k].update(v)
    valid(len(counters) == len(policies) * len(prices) * 2 * 4)
    for (_, kind, _, _), row in counters.items():
        valid(row["questions"] == 30 and (kind != "1" or row["exact"] == 30))
    return (
        [
            dict(book=m["book"], method=a, grid=g, model=t, width=k, **v)
            for (a, g, t, k), v in counters.items()
        ],
        [dict(book=m["book"], grid=g, **v) for g, v in measurements.items()],
    )


def aggregate(rows):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in ("method", "grid", "model", "width"))].append(r)
    p = np.random.default_rng(SEED).multinomial(60, np.full(60, 1 / 60), TRIALS)
    result = []
    for (a, g, t, k), records in by.items():
        valid(len({r["book"] for r in records}) == len(records) == 60)
        values = {
            w: sum(r[w] for r in records)
            for w in records[0]
            if w not in ("book", "method", "grid", "model", "width")
        }
        d = 5400 if k == "mean" else 1800
        draws = np.array([[r[v] for v in ("left", "true", "right")] for r in records], dtype="f8")
        resampled = (p @ draws) * (100 / d)
        z = np.quantile(resampled, [0.025 / 4, 0.025, 0.975, 1 - 0.025 / 4], axis=0)
        valid(values["questions"] == 1800 and values["left"] <= values["true"] <= values["right"])
        result.append(
            dict(
                method=a,
                grid=g,
                model=t,
                width=k,
                denominator=d,
                **values,
                min_delta=values["left"] * 100 / d,
                delta=values["true"] * 100 / d,
                max_delta=values["right"] * 100 / d,
                lo=z[1, 0],
                hi=z[2, 2],
                sim_lo=z[0, 0],
                sim_hi=z[3, 2],
                exact_lo=z[1, 1],
                exact_hi=z[2, 1],
                seed=SEED,
                draws=TRIALS,
            )
        )
    return result


def main(action):
    check_seals(
        "ANEMONE-PLAN",
        "ANEMONE-REPEATS-PLAN",
        "ANEMONE-CORE",
        "ANEMONE-MANY",
        "ANEMONE-EFFECT",
        "ANEMONE-CHECKS",
        "GUTEN-MATCH",
        "GARDENIA-READ-CODE",
        "GARDENIA-CHECK-CODE",
        "AZALEA-TEST-DISPLAYS",
        "AZALEA-GRADED",
        "AZALEA-RESULTS",
        "AZALEA-DISPLAY-CODE",
        "AZALEA-DECISION",
        "AZALEA-SCOPE-CODE",
        "AZALEA-CORE",
    )
    reference = labels("test")
    f = HOME / "test-scores.npz"
    valid(digest(f) == tab("azalea_test_record")[0]["sha"])
    with np.load(f) as z:
        books = z["books"]
        hits = z["hits"]
        valid(np.array_equal(z["names"], policy_names(methods()[0])))
    rows = []
    cost = []
    for j, (m, r) in enumerate(zip(catalog("test"), tab("azalea_test_displays"), strict=True)):
        valid(int(m["book"]) == int(books[j]))
        q, p = visit(m, r, reference, hits[j])
        rows.extend(q)
        cost.extend(p)
        print(j + 1, m["book"], len(rows), flush=True)
    for name, y in (("cost", cost), ("books", rows), ("summary", aggregate(rows))):
        tag = "anemone_" + name
        if action == "export":
            write(tag, y)
        valid(tab(tag) == [{k: str(v) for k, v in x.items()} for x in y])
    print("verified", len(rows), len(cost), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
