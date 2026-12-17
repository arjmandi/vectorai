"""Lock three-level source positions, then replay without looking at references."""

import json
import sys
from itertools import groupby
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.orchid import STAGES, ensure
from src.orchid_model import ORDER, extend
from src.orchid_policy import ALL, PREFERENCES, Option, chosen, literal, paths
from src.velocity_store import check_seals

from .common import write
from .edit_build import available, labeled
from .edit_scores import predictions
from .edit_select import SETTINGS, WEIGHTS, Proposal
from .ladder_views import LEVELS
from .orchid_fit import estimates, fetch, ledger, observations
from .rooted_data import tab

FIXED = OUT / "orchid-selection.json"


def choices(stage):
    return RESULTS / ("orchid_" + stage + "_plans.npz")


def forecasts(records, receipts, models, needed):
    start = clock()
    base, more = observations(records, receipts)
    sizes = np.array([r.paths.size for r in records]).T.ravel()
    stop = np.cumsum(sizes)[:-1]
    pool = [{} for _ in records]
    calc = clock()
    for k in ORDER:
        keys = sorted(t for t in needed if t[0] == k)
        if not keys:
            continue
        x = extend(base, more, k)
        for loss, group in groupby(keys, lambda v: v[1]):
            model = models[k, loss]
            for key in group:
                v = model.predict(x, num_iteration=key[2], raw_score=True, num_threads=1)
                ensure(v.shape == (sum(sizes),) and np.isfinite(v).all())
                chunks = np.split(v, stop)
                for i, p in enumerate(pool):
                    p[key] = chunks[i :: len(pool)]
        del x
    old = clock()
    types = json.loads(SETTINGS.read_text())
    ensure(tuple(WEIGHTS) == PREFERENCES)
    for i, (ident, y) in enumerate(predictions(records[0].part)):
        ensure(ident == records[i].identifier)
        previous = Proposal.from_scores(records[i], y)
        for k in ("direct", "projection"):
            pool[i][k] = [np.asarray(u, dtype="d") for u in previous.estimate(types[k])]
    ensure(all(len(u) == len(needed) + 2 for u in pool))
    return pool, (calc - start, old - calc, clock() - old)


def solve(stage, options):
    check_seals("ORCHID-SELECT-CODE", "HICKORY-SELECTION", "HICKORY-PLANS")
    spec = estimates()
    receipts = ledger(stage)
    needed = {s.source for s in options}
    begin = clock()
    models = {k: fetch(*k, proof) for k, proof in spec.items() if any(t[:2] == k for t in needed)}
    setup = clock() - begin
    table = []
    pay = []
    for part in dict.fromkeys(p for p, _ in receipts):
        start = clock()
        if stage == "dev":
            records, truth = zip(*labeled([part]), strict=True)
        else:
            records = list(available([part]))
            truth = [None] * len(records)
        pools, timing = forecasts(records, receipts, models, needed)
        total = 0.0
        extra = 0.0
        for r, b, y in zip(records, pools, truth, strict=True):
            t = clock()
            v = paths(r.paths, b, options)
            total += clock() - t
            t = clock()
            if r.i == 0:
                test = np.array([literal(r.paths, b, k) for k in options])
                ensure(np.array_equal(v, test), "Numerical decision changed")
            extra += clock() - t
            value = None
            if y is not None:
                value = np.stack([z[c] for z, c in zip(y, v.T, strict=True)], axis=1)
            table.append((part, r.i, r.identifier, v, value))
        pay.append(
            dict(
                stage=stage,
                part=part,
                papers=len(records),
                views=sum(sum(r.paths.size) for r in records),
                choices=len(options),
                setup=setup if len(pay) == 0 else 0.0,
                fields=timing[0],
                predictions=timing[1],
                older=timing[2],
                policies=total,
                checks=extra,
                elapsed=clock() - start,
            )
        )
        print(stage, part, len(table), round(clock() - start, 2), flush=True)
    ensure(len(table) == STAGES[stage] == len(set(r[2] for r in table)))
    ensure([(a, b) for a, b, *_ in table] == list(receipts))
    return table, pay


def elected():
    check_seals("ORCHID-SELECTED", "ORCHID-SELECT-CODE", "ORCHID-FIT-PLAN")
    rows = tab("orchid_selection")
    ensure(len(rows) == len(ALL))
    for j, (r, t) in enumerate(zip(rows, ALL, strict=True)):
        ensure(int(r["i"]) == j and all(str(v) == r[k] for k, v in t.dict().items()))
    scores = np.array([[float(r[k]) for k in LEVELS] for r in rows])
    want = chosen(scores)
    fixed = {k: Option(**r) for k, r in json.loads(FIXED.read_bytes()).items()}
    ensure(list(fixed.items()) == list(want.items()))
    return fixed


def archive(stage, plans, verify):
    f = choices(stage)
    if not verify and not f.exists():
        np.savez_compressed(f, **plans)
    with np.load(f) as saved:
        ensure(
            set(saved.files) == set(plans)
            and all(np.array_equal(saved[k], v) for k, v in plans.items())
        )


def main(stage, verify):
    ensure(stage in STAGES and stage != "fit")
    methods = {} if stage == "dev" else elected()
    options = ALL if stage == "dev" else tuple(methods.values())
    rows, charge = solve(stage, options)
    save = dict(
        part=[r[0] for r in rows],
        index=[r[1] for r in rows],
        id=[r[2] for r in rows],
        paths=np.asarray([r[3] for r in rows], "i"),
        methods=list(methods) if methods else np.arange(len(ALL)),
    )
    archive(stage, save, verify)
    if stage == "dev":
        grades = np.stack([r[-1] for r in rows])
        scores = grades.mean(0)
        fixed = chosen(scores)
        bundle = [
            dict(i=i, **q.dict(), **dict(zip(LEVELS, x, strict=True)), mean=x.mean())
            for i, (q, x) in enumerate(zip(ALL, scores, strict=True))
        ]
        if verify:
            ensure(fixed == elected())
            ensure([{k: str(v) for k, v in r.items()} for r in bundle] == tab("orchid_selection"))
        else:
            write("orchid_selection", bundle)
            with FIXED.open("x") as f:
                json.dump({k: v.dict() for k, v in fixed.items()}, f, indent=2)
                f.write("\n")
        for t in (
            "selected",
            "leader",
            "new_mean",
            "old_mean",
            "attention_match",
            "tangent_match",
            "finite_match",
            "shuffled_match",
            "selected_free",
        ):
            print(t, bundle[ALL.index(fixed[t])], flush=True)
    if not verify:
        write("orchid_" + stage + "_planning", charge)
    print("verified" if verify else "exported", stage, save["paths"].shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--verify" in sys.argv)
