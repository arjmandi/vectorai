"""Fit all specified objectives. No evaluation choices or references enter fitting."""

import csv
import hashlib
import sys
import time
from itertools import product

import numpy as np

from src.data import CACHE, RESULTS
from src.hickory_loss import DISTRIBUTIONS, LOSSES, ROUNDS, Chain, features, fit, stack, weights
from src.velocity_store import check_seals

from .common import write
from .edit_build import labeled
from .edit_data import FIT

AREA = CACHE / "hickory"
ORDER = tuple(product(DISTRIBUTIONS, LOSSES))


def model_path(law, loss):
    if (law, loss) not in ORDER:
        raise ValueError("Check fitted model")
    return AREA / f"{law}-{loss}.txt"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read_models():
    import lightgbm as lgb

    with (RESULTS / "hickory_fit.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [(r["law"], r["loss"]) for r in rows] != list(ORDER):
        raise ValueError("Check training receipts")
    models = {}
    for r in rows:
        key = (r["law"], r["loss"])
        file = model_path(*key)
        if digest(file) != r["sha256"]:
            raise ArithmeticError("Model changed")
        models[key] = lgb.Booster(model_file=str(file))
    return models


def run(pilot):
    check_seals(
        "EDIT_BUILD",
        "HICKORY-PLAN",
        "HICKORY-FIT-PLAN",
        "HICKORY-CORE",
        "HICKORY-LOSS",
        "HICKORY-FIT-CODE",
    )
    AREA.mkdir(exist_ok=True, parents=True)
    records = []
    begin = time.perf_counter()
    for rec, y in labeled(FIT):
        if rec.part not in FIT:
            raise ValueError("Wrong calibration set")
        records.append((rec, y))
        if pilot and len(records) == 45:
            break
    if len(records) != (45 if pilot else 1263) or len({r.identifier for r, _ in records}) != len(
        records
    ):
        raise ValueError("Missing or repeated paper")
    matrix = stack([features(r) for r, _ in records])
    target = stack([y for _, y in records])
    if not pilot and len(matrix) != 106131:
        raise ArithmeticError("Graph size changed")
    common = time.perf_counter() - begin
    print(matrix.shape, len(target), common, flush=True)
    stats = []
    steps = 8 if pilot else ROUNDS[-1]
    for name in DISTRIBUTIONS:
        start = time.perf_counter()
        chain = Chain.from_laws([weights(row, name) for row, _ in records])
        built = time.perf_counter() - start
        for loss in LOSSES:
            t = time.perf_counter()
            model = fit(matrix, target, chain, loss, steps)
            wall = time.perf_counter() - t
            file = (AREA / "pilot.txt") if pilot else model_path(name, loss)
            model.save_model(str(file))
            s = model.predict(matrix, raw_score=True, num_threads=2)
            err = s - target
            risk = float(err @ chain.gradient(err, loss) / (2 * len(records)))
            if not np.isfinite(risk) or risk < -1.0e-10:
                raise ArithmeticError("Invalid training loss")
            stats.append(
                dict(
                    law=name,
                    loss=loss,
                    papers=len(records),
                    views=len(target),
                    active=np.count_nonzero(np.concatenate(chain.p)),
                    features=matrix.shape[1],
                    rounds=steps,
                    common=common,
                    distribution=built,
                    fit=wall,
                    risk=risk,
                    bytes=file.stat().st_size,
                    sha256=digest(file),
                )
            )
            print(name, loss, wall, risk, file.stat().st_size, flush=True)
            write("hickory_pilot" if pilot else "hickory_fit", stats)


if __name__ == "__main__":
    run({"pilot": True, "fit": False}[sys.argv[1]])
