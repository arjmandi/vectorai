"""Reopen the sealed offers and produce numerical inputs without a target."""

import sys
from time import perf_counter as clock

import numpy as np

from src.acacia_features import RAW, features
from src.data import CACHE
from src.guten import check
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .acacia_inputs import books, offer, stem
from .common import write

HOME = CACHE / "acacia"


def commit(k, rows, act):
    check(act in ("export", "verify"))
    if act == "export":
        write(k, rows)
    for x, y in zip(rows, table(k), strict=True):
        check(set(x) == set(y))
        for t, v in x.items():
            if t.endswith("seconds"):
                check(float(y[t]) >= 0 and v >= 0)
            else:
                check(y[t] == str(v), f"{t} changed in {k}")
    print(k, act, len(rows), flush=True)


def inputs(part):
    from .sycamore_predict import name, validate

    check_seals(
        "ACACIA-FORECAST-PLAN",
        "ACACIA-DECISION-PLAN",
        "ACACIA-FEATURES-CORE",
        "ACACIA-FEATURES-CODE",
        "ACACIA-" + part.upper() + "-INPUTS",
    )
    rows = table(stem(part))
    for j, ((meta, b, shelf, guard, questions), ref) in enumerate(
        zip(books(part), table("sycamore_" + part + "_views"), strict=True)
    ):
        file = name(part, "forecast", meta["book"])
        check(ref["book"] == meta["book"] and digest(file) == ref["forecast"])
        with np.load(file) as z:
            bank = validate(dict(z), shelf.ptr)
        t = clock()
        lengths, xs, ps = [], [], []
        for i, slots in enumerate(questions):
            row = rows[30 * j + i]
            o = offer(shelf, guard, slots)
            check(
                row["book"] == meta["book"]
                and row["sha"] == o.fingerprint()
                and int(row["question"]) == i
            )
            x, p = features(o, bank, i, b.questions[i])
            lengths.append(len(x))
            xs.append(x)
            ps.append(p)
        ptr = np.cumsum([0, *lengths], dtype="i8")
        x, p = np.vstack(xs), np.vstack(ps)
        check(x.shape == (ptr[-1], 181) and p.shape == (ptr[-1], len(RAW)))
        yield meta, ptr, x, p, clock() - t


def dev():
    check_seals("ACACIA-VAL-FEATURES")
    data = []
    for r in table("acacia_val_features"):
        path = HOME / ("obs_" + r["book"] + ".npz")
        check(digest(path) == r["sha"])
        with np.load(path) as a:
            ptr, x, p = a["ptr"], a["x"], a["p"]
        check(fingerprint(ptr, x, p) == r["values"])
        data.append((int(r["book"]), ptr, x, p))
    check(len(data) == 16)
    return data


def run(act):
    check(act in ("export", "verify"))
    if act == "verify":
        check_seals("ACACIA-VAL-FEATURES")
    HOME.mkdir(exist_ok=True, parents=True)
    stats = []
    start = clock()
    for meta, ptr, x, p, t in inputs("val"):
        path = HOME / ("obs_" + meta["book"] + ".npz")
        check(act == "export" or path.exists())
        sha = save(path, dict(ptr=ptr, x=x, p=p))
        stats.append(
            dict(
                book=meta["book"],
                views=len(x),
                inputs=x.shape[1],
                values=fingerprint(ptr, x, p),
                seconds=t,
                bytes=path.stat().st_size,
                sha=sha,
            )
        )
        print(act, len(stats), meta["book"], len(x), round(clock() - start, 2), flush=True)
    commit("acacia_val_features", stats, act)
    if act == "verify":
        dev()


if __name__ == "__main__":
    run(*sys.argv[1:])
