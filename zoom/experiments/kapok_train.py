"""Verify the frozen fitting bank and reproduce every fitted tree without held labels."""

import sys
import time

import lightgbm as gb
import numpy as np

from src.guten import check
from src.kapok_inputs import load, stored
from src.kapok_learn import CASES, ROUNDS, SEED, base, fit, models, path, predict, training
from src.kapok_targets import labels
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("pilot", "fit", "again", "load"))
    check_seals(
        "KAPOK-LEARN-PLAN",
        "KAPOK-INPUTS",
        "KAPOK-RESPONSE",
        "KAPOK-LEARN",
        "KAPOK-TRAIN-CODE",
        "KAPOK-FIT-FEATURES",
        "KAPOK-FIT-GRADED",
    )
    if act == "pilot":
        batch = next(stored("fit"))
        y = np.zeros(len(batch.x), "i1")
        for a, z in zip(batch.ptr[::2], batch.ptr[1::2], strict=False):
            y[a + batch.column("cross_margin")[a:z].argmax()] = 1
        data = training(batch, y)
        geom = batch.response()
        for case in CASES:
            m, _ = fit(batch, y, geom, data, case, trees=3)
            x = predict(batch, m, case[1], 3)
            check(np.isfinite(x).all())
            print("synthetic", *case, len(x), m.num_trees(), flush=True)
        return
    if act in ("again", "load"):
        check_seals("KAPOK-MODELS")
    if act == "load":
        tools = models()
        batch = next(stored("fit"))
        for case, r in zip(CASES, table("kapok_models"), strict=True):
            model = tools[case]
            x = predict(batch, model, case[1], ROUNDS[-1])
            check(float(x.sum()) == float(r["probe"]))
        print("reopened", len(tools), "models", flush=True)
        return
    start = time.perf_counter()
    batch = load("fit")
    y = labels(batch)
    data = training(batch, y)
    response = batch.response()
    for step in (1, 16):
        response.solver(step)
    setup = time.perf_counter() - start
    print("verified", batch.x.shape, y.sum(), round(setup, 2), flush=True)
    stats = []
    pilot = next(stored("fit"))
    for j, c in enumerate(CASES):
        t = time.perf_counter()
        m, trace = fit(batch, y, response, data, c, trace=True)
        elapsed = time.perf_counter() - t
        file = path(c)
        proof = m.model_to_string()
        if act == "fit":
            with file.open("x") as f:
                f.write(proof)
        else:
            check(file.read_text() == proof)
        before = predict(pilot, m, c[1], ROUNDS[-1])
        copied = gb.Booster(params={"num_threads": 1}, model_file=str(file))
        check(np.array_equal(before, predict(pilot, copied, c[1], ROUNDS[-1])))
        end = predict(batch, copied, c[1], ROUNDS[-1])
        origin = base(batch, c[1])
        if c[0] != "rank":
            first = response.evaluate(c[0], origin, y)
            last = response.evaluate(c[0], end, y)
            check(np.isclose(sum(trace[0]), first.loss) and last.loss < first.loss)
        page = response.evaluate("page", end, y)
        row = dict(
            family=c[0],
            start=c[1],
            library=gb.__version__,
            seed=SEED,
            pages=len(batch.ptr) - 1,
            proposals=len(y),
            positive=int(y.sum()),
            features=len(batch.names),
            trees=m.num_trees(),
            logloss=float(page.stats[:, 0].mean()),
            probe=float(before.sum()),
            bytes=file.stat().st_size,
            sha=digest(file),
        )
        if act == "fit":
            row.update(setup=setup, seconds=elapsed)
        else:
            ref = table("kapok_models")[j]
            check(all(str(v) == ref[k] for k, v in row.items()))
        stats.append(row)
        print(act, *c, row["sha"], round(elapsed, 2), flush=True)
    if act == "fit":
        write("kapok_models", stats)
    print("checked", act, len(stats), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
