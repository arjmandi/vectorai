"""Re-sum two fixed chronologies at every price in every historical article draw."""

import sys
from time import perf_counter as clock

import numpy as np

from src.baobab import BILLS, Chain, sweep
from src.baobab_report import compact, reports
from src.data import RESULTS
from src.guava import Bursts
from src.guten import check
from src.lychee import bids
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def seal(stage):
    check(stage in ("tune", "check"))
    uid = stage.upper()
    check_seals(
        "BAOBAB-PLAN",
        "BAOBAB-CORE",
        "BAOBAB-CODE",
        "SUNDEW-" + uid + "-PRICES",
        "CHERRY-" + uid + "-GRADED",
        "CHERRY-GRADE-CORE",
        "CHERRY-GRADE-CODE",
        "MINT-" + uid + "-GRADED",
        "MINT-GRADE-CODE",
        "GUAVA-CORE",
    )


def inputs(stage):
    from src.cherry import NAMES
    from src.cherry_grade import Study

    from .cherry_fit import reopen
    from .guava import prior
    from .mint_grade import fixed_panel, prepare
    from .sundew_price import reopen as price

    data = prior(stage)
    before = prepare(stage, data["limit"])
    study = Study.make(before, reopen(stage))
    w, count, panel, anchor, prices = fixed_panel(stage, before, data["fixed"])
    check(
        [{k: str(v) for k, v in row.items()} for row in prices] == table("mint_" + stage + "_costs")
    )
    earlier = price(stage)
    check(np.array_equal(earlier["counts"], count))
    check(np.array_equal(earlier["valid"], (count > 0).all(1)))
    ref = (w @ anchor[:, :4]) / np.where(count > 0, count, np.nan)
    charges = earlier["programs"][:, :2, 19]
    cluster = study.book.cluster
    route = {}
    for name in ("local", "full"):
        v, x, y, scale, decay = study.setup(NAMES.index(name))
        u, h = bids(x, y, scale, decay)
        route[name] = (u, h, v[:, :, :4], cluster)
    return route, w, count, ref, charges, panel


def capture(route, data, progress):
    u, h, v, g = route
    w, count, ref, cost, panel = data
    engine = Chain.make(u, h, v, g, w.shape[1])
    path = Bursts.make(u, h)
    r = sweep(engine, w, count, ref, cost, panel, progress)
    take = np.array([0, 1, 7, 128, 759, 2000, 5724, 8128, 10000])
    for j, b in enumerate(BILLS):
        k = (count[take, 0] * b // 2048).astype(int)
        x, m = path.apply(g, w[take], k, v)
        check(np.array_equal(r["samples"][take, j, 0], m))
        check(np.max(abs(r["samples"][take, j, 1:5] - x / count[take])) < 1e-10)
    return r


def record(path, data=None, save=False):
    if save:
        check(data is not None)
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(path) as a:
        stored = dict(a)
    if data is not None:
        check(set(data) == set(stored))
        for k, y in stored.items():
            check(np.array_equal(y, data[k], equal_nan=y.dtype.kind == "f"), "Replay failed " + k)
    return stored


def run(stage, act):
    check(act in ("export", "verify", "replay"))
    seal(stage)
    save = act == "export"
    private = act != "replay"
    if not save:
        check_seals("BAOBAB-" + stage.upper())
    start = clock()
    if private:
        routes, *data = inputs(stage)
    root = "baobab_" + stage + "_"
    for name in ("local", "full"):

        def progress(i, name=name):
            print(stage, act, name, i, round(clock() - start, 2), flush=True)

        outputs = capture(routes[name], data, progress) if private else None
        tag = root + name + "_"
        reopened = record(RESULTS / (tag + "record.npz"), outputs, save)
        rows = reports(stage, name, reopened)
        record(RESULTS / (tag + "budgets.npz"), compact(reopened), save)
        for key, z in rows.items():
            if save:
                write(tag + key, z)
            check(table(tag + key) == [{k: str(v) for k, v in r.items()} for r in z])
            print("verified", stage, act, name, key, len(z), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
