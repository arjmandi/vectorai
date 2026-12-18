"""Reconstruct the exact ceiling with universal literal protection for each question."""

import sys
from time import perf_counter as clock

import numpy as np

from src.banyan import COLUMNS, Index, audit
from src.data import RESULTS
from src.dogwood import BASES
from src.guten import check
from src.ironwood import INF
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .acacia_inputs import SIZE, books, offer, stem
from .ironwood import load


def file(part):
    check(part in SIZE)
    return RESULTS / ("banyan_" + part + "_book.npz")


def inspect(d, a, g):
    check(tuple(d["labels"]) == COLUMNS and np.array_equal(d["books"], a["books"]))
    y = d["outcomes"]
    check(y.shape == (len(d["books"]), 30, 3, len(COLUMNS)))
    check((y >= 0).all() and (y[..., :4] <= 1).all())
    check((y[..., 1:4].sum(-1) == 1).all())
    z = a["price"][:, :, 0, 1]
    check((y[..., 1] == (z == 0)).all() and (y[..., 2] == (z == INF)).all())
    check((y[..., 0] == y[..., 1] + y[..., 9]).all())
    check((y[..., 0] >= g["possible"][:, :, 1]).all() and (y[..., 0] <= (z < INF)).all())
    check(np.all(y[:, :, :-1, 0] <= y[:, :, 1:, 0]))
    return y


def restore(part):
    check_seals("BANYAN-" + part.upper() + "-PRICES")
    a, p, g = load(part)
    with np.load(file(part)) as z:
        y = inspect(dict(z), a, g)
    return y, a, p, g


def run(part, act):
    from .guten_enroll import labels, targets

    check(part in SIZE and act in ("export", "verify"))
    base = "BANYAN-" + part.upper()
    check_seals(
        "BANYAN-PLAN",
        "BANYAN-CORE",
        "BANYAN-CODE",
        "IRONWOOD-PLAN",
        "IRONWOOD-CORE",
        "IRONWOOD-CODE",
        "ACACIA-" + part.upper() + "-INPUTS",
    )
    if part == "test":
        check_seals("BANYAN-VAL-PRICES")
    if act == "verify":
        check_seals(base + "-PRICES")
    a, p, g = load(part)
    t = clock()
    census, truth = table(stem(part)), labels(part)
    result = []
    for j, (meta, _, shelf, guard, questions) in enumerate(books(part)):
        b = int(meta["book"])
        check(b == a["books"][j])
        _, marks, task = targets(meta, truth)
        index = Index(shelf, guard)
        sub = []
        for i, slots in enumerate(questions):
            r = offer(shelf, guard, slots)
            check(r.fingerprint() == census[30 * j + i]["sha"])
            base = tuple(r.views[k] for k in p["choices"][j, i, -len(BASES)])
            sub.append(
                audit(index, shelf, guard, base, marks[i], task.spans[i], a["price"][j, i, 0, 1])
            )
        local = np.stack(sub)
        result.append(local)
        print(
            part,
            act,
            j + 1,
            b,
            int(local[..., 7].max()),
            int(local[..., 11].max()),
            round(clock() - t, 3),
            flush=True,
        )
    data = dict(books=a["books"], labels=np.array(COLUMNS), outcomes=np.stack(result))
    inspect(data, a, g)
    check(act == "export" or file(part).exists())
    print(part, act, save(file(part), data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
