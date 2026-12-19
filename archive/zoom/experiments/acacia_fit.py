"""Held-book probability forecasts. Test labels are never opened here."""

import sys
from time import perf_counter as clock

import numpy as np

from src.acacia_features import PANEL
from src.acacia_fit import losses, selection, train
from src.acacia_flow import Q
from src.guten import check
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .acacia_features import HOME, commit, dev, inputs
from .acacia_inputs import books, offer, stem


def fixed():
    check_seals(
        "ACACIA-PLAN",
        "ACACIA-INPUTS-PLAN",
        "ACACIA-FLOW-PLAN",
        "ACACIA-FORECAST-PLAN",
        "ACACIA-DECISION-PLAN",
        "ACACIA-VAL-INPUTS",
        "ACACIA-VAL-FEATURES",
        "ACACIA-CORE",
        "ACACIA-INPUT-CODE",
        "ACACIA-FLOW-CORE",
        "ACACIA-FEATURES-CORE",
        "ACACIA-FEATURES-CODE",
        "ACACIA-FIT-CORE",
        "ACACIA-FIT-CODE",
    )


def outcomes(r, intervals, key):
    result = np.array(
        [any(u <= a < b <= v for u, v in view for a, b, _ in intervals) for view in r.views]
    )
    direct = np.array([bool(key.strip()) and any(key in s for s in parts) for parts in r.source])
    check(np.array_equal(result, direct) and r.outcome.found(result))
    return result


def development(data):
    from .guten_enroll import labels, targets

    truth = labels("val")
    rows = table(stem("val"))
    marked = []
    for j, (meta, _, shelf, guard, questions) in enumerate(books("val")):
        check(meta["split"] == "val" and int(meta["book"]) == data[j][0])
        _, refs, task = targets(meta, truth)
        y = []
        for i, slots in enumerate(questions):
            r = offer(shelf, guard, slots)
            check(r.fingerprint() == rows[30 * j + i]["sha"])
            y.append(outcomes(r, task.spans[i], refs[i].target))
        check(np.array_equal(np.diff(data[j][1]), [len(g) for g in y]))
        marked.append(np.concatenate(y))
    return marked


def path(part, book):
    return HOME / (part + "_prob_" + str(int(book)) + ".npz")


def key(part):
    return "acacia_" + part + "_probabilities"


def emit(part, act, book, fold, ptr, x, p, model):
    t = clock()
    values = model.predict(x, p)
    d = clock() - t
    f = path(part, book)
    check(f.exists() or act == "export")
    sha = save(f, dict(ptr=ptr, values=values))
    row = dict(
        part=part,
        book=int(book),
        fold=fold,
        views=len(x),
        models=len(PANEL),
        inputs=fingerprint(ptr, x, p),
        grid=fingerprint(values),
        sha=sha,
        seconds=d,
        bytes=f.stat().st_size,
    )
    return row, values


def selected():
    check_seals("ACACIA-VAL-FIT")
    choice = table("acacia_choice")
    check(tuple(r["name"] for r in choice) == PANEL)
    (j,) = [k for k, r in enumerate(choice) if int(r["selected"])]
    check(j == int(np.argmin([float(r["loss"]) for r in choice])))
    return j


def read(part, row):
    check_seals("ACACIA-" + part.upper() + "-FIT")
    f = path(part, row["book"])
    check(row["part"] == part and digest(f) == row["sha"])
    with np.load(f) as z:
        ptr = z["ptr"]
        v = z["values"]
    check(
        ptr.shape == (31,)
        and ptr[0] == 0
        and ptr[-1] == int(row["views"])
        and (np.diff(ptr) > 0).all()
    )
    check(v.shape == (ptr[-1], len(PANEL)) and v.dtype == np.dtype("i4"))
    check(0 <= v.min() <= v.max() <= Q and fingerprint(v) == row["grid"])
    return ptr, v


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    fixed()
    if act == "verify":
        check_seals("ACACIA-" + part.upper() + "-FIT")
    if part == "test":
        selected()
    start = clock()
    data = dev()
    truth = development(data)
    print("verified", "development", len(truth), round(clock() - start, 3), flush=True)
    stats = []
    predictions = []
    if part == "val":
        scores = np.full((16, 30, len(PANEL)), np.nan)
        for k in range(4):
            t = clock()
            fit = [j for j in range(16) if j % 4 != k]
            model, r = train(data, truth, fit)
            stats.append(dict(fold=k, seconds=clock() - t, **r))
            for j in range(k, 16, 4):
                check(j not in fit)
                book, ptr, x, p = data[j]
                row, v = emit(part, act, book, k, ptr, x, p, model)
                check(row["inputs"] == table("acacia_val_features")[j]["values"])
                predictions.append(row)
                scores[j] = losses(v, truth[j], ptr)
            print(part, k, r["steps1"], r["steps2"], round(clock() - start, 2), flush=True)
        predictions.sort(key=lambda d: next(j for j, t in enumerate(data) if d["book"] == t[0]))
        choice = selection(scores.reshape(480, -1))
        commit("acacia_choice", choice, act)
    else:
        t = clock()
        model, r = train(data, truth, list(range(16)))
        stats.append(dict(fold=-1, seconds=clock() - t, **r))
        del data, truth
        for meta, ptr, x, p, elapsed in inputs("test"):
            row, _ = emit(part, act, meta["book"], -1, ptr, x, p, model)
            predictions.append(dict(**row, feature_seconds=elapsed))
            print(
                part,
                len(predictions),
                row["book"],
                row["views"],
                round(clock() - start, 2),
                flush=True,
            )
    commit("acacia_" + part + "_fits", stats, act)
    commit(key(part), predictions, act)
    if act == "verify":
        selected()
        for row in table(key(part)):
            read(part, row)


if __name__ == "__main__":
    run(*sys.argv[1:])
