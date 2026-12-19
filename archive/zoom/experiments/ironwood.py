"""Whole-source replacement prices with separately verified physical witnesses."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_grade import limits
from src.data import RESULTS
from src.dogwood import BASES
from src.guten import check
from src.ironwood import INF, SCOPES, validate
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .acacia_inputs import SIZE, books, offer, stem
from .dogwood import restore


def file(part):
    check(part in SIZE)
    return RESULTS / ("ironwood_" + part + "_book.npz")


def inspect(a, p, g):
    check(np.array_equal(a["books"], p["books"]) and np.array_equal(a["books"], g["books"]))
    check(tuple(a["base"]) == BASES and tuple(a["scope"]) == SCOPES)
    score = a["price"]
    check(score.shape == (len(a["books"]), 30, len(BASES), 2, 3))
    check(a["optimistic"].shape == a["states"].shape == score.shape)
    check((a["optimistic"] <= score).all() and (a["states"] >= 0).all())
    check(
        (score[:, :, :, 0] <= score[:, :, :, 1]).all()
        and (score >= 0).all()
        and (score <= INF).all()
    )
    check((score[..., 1:] <= score[..., :-1]).all())
    check((score[:, :, :, 0] == a["optimistic"][:, :, :, 0]).all())
    check(np.all((score < INF) == a["limit"][:, :, None]))
    check(np.all(g["possible"][:, :, :14:2] <= (score[:, :, :, 1] == 0)))
    check(np.all(g["hit"][:, :, -len(BASES) :] <= (score[:, :, :, 1] == 0)))
    return a


def load(part):
    check_seals("IRONWOOD-" + part.upper() + "-PRICES")
    p, g = (restore(part, s) for s in ("placed", "graded"))
    with np.load(file(part)) as z:
        a = inspect(dict(z), p, g)
    return a, p, g


def run(part, act):
    from .guten_enroll import labels, targets

    check(part in SIZE and act in ("export", "verify"))
    base = "IRONWOOD-" + part.upper()
    check_seals(
        "IRONWOOD-PLAN",
        "IRONWOOD-CORE",
        "IRONWOOD-CODE",
        "DOGWOOD-PLAN",
        "DOGWOOD-CORE",
        "DOGWOOD-CODE",
        "ACACIA-" + part.upper() + "-INPUTS",
    )
    if part == "test":
        check_seals("IRONWOOD-VAL-PRICES")
    if act == "verify":
        check_seals(base + "-PRICES")
    p, g = (restore(part, s) for s in ("placed", "graded"))
    census, truth = table(stem(part)), labels(part)
    order = []
    outcomes = []
    ceiling = []
    t = clock()
    for j, (meta, _, shelf, guard, questions) in enumerate(books(part)):
        b = int(meta["book"])
        order.append(b)
        check(b == p["books"][j] == g["books"][j])
        _, marks, task = targets(meta, truth)
        ceiling.append(limits(guard, task)[:, :2])
        local = []
        for i, slots in enumerate(questions):
            r = offer(shelf, guard, slots)
            check(r.fingerprint() == census[30 * j + i]["sha"])
            anchors = p["choices"][j, i, -len(BASES) :]
            cache = {}
            values = []
            for path in anchors:
                k = tuple(path)
                if k not in cache:
                    x = tuple(r.views[a] for a in path)
                    cache[k] = np.stack(
                        [
                            validate(shelf, guard, marks[i], task.spans[i], x, on)
                            for on in (False, True)
                        ]
                    )
                values.append(cache[k])
            local.append(np.stack(values))
        outcomes.append(np.stack(local))
        print(part, act, j + 1, b, round(clock() - t, 3), flush=True)
    total = np.stack(outcomes)
    data = dict(
        books=np.array(order, "i"),
        base=np.array(BASES),
        scope=np.array(SCOPES),
        limit=np.stack(ceiling),
        price=total[..., 0].astype("u1"),
        optimistic=total[..., 1].astype("u1"),
        states=total[..., 2],
    )
    inspect(data, p, g)
    check(act == "export" or file(part).exists())
    print(part, act, save(file(part), data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
