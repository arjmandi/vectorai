"""Fit and freeze depth assignments for the expanded validation panel before scoring them."""

from time import perf_counter

import numpy as np

from src.edge_data import digest
from src.rungs_policy import Queue, key, keys
from src.rungs_signals import columns, entry, fit, next_prices, order, predict
from src.tally_data import HOME
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .tally_select import checks, data_for, frozen, read

FILE = HOME / "rungs.npz"
FIRST = HOME / "rungs-first.cbm"
SECOND = HOME / "rungs-second.cbm"


def seal():
    checks()
    for name in ("RUNGS-PLAN", "RUNGS-CODE", "TALLY-OBSERVED", "TALLY-DISPLAY"):
        verify(name + ".sha256")


def snapshot(file, model, z):
    from catboost import CatBoostRegressor

    model.save_model(str(file))
    new = CatBoostRegressor().load_model(str(file))
    if not np.array_equal(predict(model, z), predict(new, z)):
        raise ArithmeticError("Different forecasts after reload")
    return digest(file)


def main():
    seal()
    choices = frozen()
    epoch = choices["count12"].epoch
    data = data_for("reserve")
    x, y, labels, folds = columns(data, read(data, "reserve", epoch), choices, training=True)
    if x[:, 0].sum() != 427930:
        raise ArithmeticError("Changed inputs")
    t0 = perf_counter()
    first, second, stats = fit(x, y, labels, folds)
    stats.update(
        seconds=perf_counter() - t0,
        early=snapshot(FIRST, first, x),
        middle=snapshot(SECOND, second, np.column_stack((x, y))),
    )
    write("rungs_model", [stats])
    print("routing fit", stats["n"], stats["r"], stats["rmse"], flush=True)
    data = data_for("valid")
    x, y, labels, folds = columns(data, read(data, "valid", epoch), choices, training=False)
    if len(labels) or len(folds):
        raise ArithmeticError("Received answers")
    c, h, prior = entry(x, predict(first, x))
    both = np.column_stack((x, y))
    later = predict(second, both)
    b = next_prices(x, y, later)
    rank = order(data)
    queue = Queue(rank, c, h, b, prior)
    selection, ledger = {}, []
    for size, f, policy in keys():
        take, rows = queue.decide(size, f, policy)
        if policy == "index":
            paid = take > 0
            if paid.any() and not np.array_equal(predict(second, both[paid]), later[paid]):
                raise ArithmeticError("Changed middle price under partial input")
            print("index", size, f, np.bincount(take), sum(k["waves"] for k in rows), flush=True)
        selection[key(size, f, policy)] = take
        ledger += rows
    np.savez(
        FILE,
        **selection,
        ids=identity(data),
        rank=rank,
        tokens=c,
        first=h["index"],
        next=b["index"],
    )
    write("rungs_charges", ledger)
    write(
        "rungs_lock",
        [dict(epoch=epoch, n=len(data), units=c.sum(), plans=len(selection), sha256=digest(FILE))],
    )


if __name__ == "__main__":
    main()
