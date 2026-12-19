"""Train only on the fitting stories. Freeze predictions without validation or test marks."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.fable import check
from src.fable_features import assemble, overlaps
from src.fable_model import BUDGETS, HEADS, Fit, forecast, train
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .fable_data import ROOT, catalog, fitting, inputs
from .fable_encode import load_scores, reopen
from .reader_replay import records


def model_path(budget, k):
    check(k in HEADS and budget in BUDGETS)
    return ROOT / f"{budget}-{k}.lgb"


def file(budget, story):
    check(budget in BUDGETS)
    return ROOT / f"forecast-{budget}-{int(story)}.npz"


def records_path(budget):
    return "fable_" + budget + "_scores"


def saved(meta, cost):
    f = file(cost["budget"], meta["story"])
    check(meta["story"] == cost["story"] and meta["input"] == cost["input"])
    check(digest(f) == cost["sha"] and meta["split"] == cost["split"])
    with np.load(f) as z:
        a = {k: z[k] for k in z.files}
    pred = {k: a.pop(k) for k in (*HEADS[:-1], "reach")}
    words = a.pop("words")
    q, n = int(meta["questions"]), int(meta["sections"])
    check(len(words) == n and int(words.sum()) == int(meta["words"]))
    check(pred["reach"].shape == (q, n, n) and np.isfinite(pred["reach"]).all())
    check(
        all(
            v.shape == (q, n) and np.isfinite(v).all()
            for k, v in {**a, **pred}.items()
            if k != "reach"
        )
    )
    return words, a, pred


def options(budget):
    check(budget in BUDGETS)
    return ("bge", "msmarco")[: BUDGETS.index(budget)]


def fit(budget, pilot=False):
    import lightgbm as lgb

    kinds = options(budget)
    check_seals(
        "FABLE-PLAN",
        "FABLE-FIT-PLAN",
        "FABLE-DATA",
        "FABLE-FLOW",
        "FABLE-FIT-CODE",
        *("FABLE-" + k.upper() for k in kinds),
    )
    t0 = clock()
    inventory = {k: load_scores(k) for k in kinds}

    def panel(meta):
        dense = {}
        for k in kinds:
            dense.update(reopen(meta, inventory[k][meta["story"]]))
        s = inputs(meta)
        start = clock()
        p = assemble(overlaps(s), dense)
        return p, clock() - start

    train_rows = catalog("train")
    if pilot:
        train_rows = train_rows[:8]
    blocks = []
    load_s = 0.0
    for i, meta in enumerate(train_rows):
        v, elapsed = panel(meta)
        load_s += elapsed
        blocks.append(Fit.rows(v, fitting(meta)))
        if i % 40 == 0:
            print("assemble", budget, i + 1, round(clock() - t0, 3), flush=True)
    data = Fit.join(blocks)
    del blocks
    if not pilot:
        check(len(data.sizes) == 8548 and len(data.values) == 153020 and np.sum(data.more) > 778)
    prep = clock() - t0
    logs = []
    models = {}
    for k in HEADS:
        model, row = train(k, data, steps=10 if pilot else None)
        if pilot:
            models[k] = model
        else:
            f = model_path(budget, k)
            model.save_model(str(f))
            loaded = lgb.Booster(model_file=str(f))
            x = data.data(k)[0][:256]
            check(
                np.array_equal(
                    loaded.predict(x, num_threads=1, raw_score=True),
                    model.predict(x, num_threads=1, raw_score=True),
                )
            )
            row.update(sha=digest(f), bytes=f.stat().st_size)
            models[k] = loaded
        logs.append(dict(budget=budget, **row))
        print("fit", k, row["rows"], round(row["seconds"], 3), round(row["loss"], 4), flush=True)
    meta = dict(
        budget=budget,
        stories=len(train_rows),
        questions=len(data.sizes),
        comparisons=len(data.values),
        sections=sum(int(t["sections"]) for t in train_rows),
        needed=int(data.member.sum()),
        initial=int(data.first.sum()),
        candidates=len(data.exposed),
        later=int(sum(data.more)),
        transitions=len(data.groups),
        features=data.values.shape[-1],
        time=prep,
        feature_time=load_s,
    )
    del data
    costs = []
    for sp in ("train",) if pilot else ("val", "test"):
        for i, row in enumerate(train_rows if pilot else catalog(sp)):
            book = row["story"]
            v, dt = panel(row)
            pred, t = forecast(v, models)
            if pilot:
                print(sp, book, v.shape, t, flush=True)
                continue
            f = file(budget, book)
            np.savez(f, words=v.words, **v.raw, **pred)
            cost = dict(
                split=sp,
                story=book,
                budget=budget,
                input=row["input"],
                queries=v.shape[0],
                sections=v.shape[1],
                feature_s=dt,
                **t,
                seconds=dt + sum(t.values()),
                sha=digest(f),
                bytes=f.stat().st_size,
            )
            saved(row, cost)
            costs.append(cost)
            print("forecast", sp, i + 1, book, round(cost["seconds"], 4), flush=True)
    if not pilot:
        key = "fable_" + budget + "_"
        write(key + "fit", logs)
        write(key + "prep", [meta])
        write(records_path(budget), costs)
    print("verified", budget, len(costs), meta, round(clock() - t0, 3))


def replay(budget):
    import lightgbm as lgb

    costs = {r["story"]: r for r in records(records_path(budget))}
    check(len(costs) == 46)
    for r in records("fable_" + budget + "_fit"):
        path = model_path(budget, r["head"])
        check(r["sha"] == digest(path))
        model = lgb.Booster(model_file=str(path))
        check(model.num_trees() == int(r["trees"]))
    for sp in ("val", "test"):
        for r in catalog(sp):
            saved(r, costs[r["story"]])
    print("checked", budget, len(costs))


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[1] in BUDGETS)
    name, mode = sys.argv[1:]
    check(mode in ("pilot", "fit", "check"))
    if mode == "check":
        replay(name)
    else:
        check(mode == "pilot" or not (RESULTS / (records_path(name) + ".csv")).exists())
        fit(name, mode == "pilot")
