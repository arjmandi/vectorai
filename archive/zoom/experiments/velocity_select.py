"""Choose on eleven stories, then construct the calibration account on 59 others."""

import csv
from time import perf_counter

import numpy as np

from src.folio_data import ROOT, digest
from src.folio_handles import commit, references
from src.velocity_apply import budgets, optimistic
from src.velocity_fit import (
    DEPTHS,
    PLANS,
    Path,
    compare,
    fit_gates,
    offers,
    packed,
    risks,
    unpacked,
)
from src.velocity_law import margin
from src.velocity_store import HOME, check_seals, read

STORE = HOME / "readouts.npz"
RESULTS = ROOT / "results"


def write(name, items):
    with (RESULTS / f"velocity_{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)


def load_training(group, start, stop, inventory):
    if not (0 <= start < stop <= 118 and len(group) == len(inventory) == 118):
        raise ValueError("Check training block boundaries")
    for number in range(start, stop):
        ref = group[number]
        info, data = read(ref)
        expected = inventory[number]
        tails = ref.requests()["tails"]
        if (
            ref.article != number
            or info["sha256"] != expected["sha256"]
            or info["suffix"] != commit(tails)
            or info["document"] != commit(ref.open().prefix)
            or any(str(info[k]) != v for k, v in expected.items())
        ):
            raise ValueError("Mismatched recorded result")
        yield Path(number, info["prefix"], np.array(list(map(len, tails)), np.int64), **data)


def load_models():
    check_seals("VELOCITY-FIT-CODE", "VELOCITY-FIT")
    with (RESULTS / "velocity_fit.csv").open() as f:
        (item,) = list(csv.DictReader(f))
    if item["sha256"] != digest(STORE.read_bytes()):
        raise ArithmeticError("Wrong set of early readouts")
    with np.load(STORE, allow_pickle=False) as archive:
        return unpacked(archive)


def profile(data, group, gates):
    rows = []
    for key in PLANS:
        seq = [offers(x, gates[key]) for x in group]
        y = np.concatenate([q.final for q in group])
        n = len(y)
        for j, d in enumerate(DEPTHS):
            z = np.concatenate([s.logits[:, j] for s in seq])
            stats = compare(z, y)
            right = z.argmax(1) == y.argmax(1)
            sizes = [len(x.final) for x in group]
            match = np.split(right, np.cumsum(sizes)[:-1])
            rows.append(
                dict(
                    group=data,
                    method=key,
                    stop=d,
                    **stats,
                    articles=len(group),
                    balanced=float(np.mean([p.mean() for p in match])),
                    rmse=float(np.sqrt(stats["squared"] / (4 * n))),
                    tokens=sum(int(q.length.sum()) for q in group),
                    full_margin=float(margin(y).mean()),
                    parameters=gates[key][j].elements,
                )
            )
    return rows


def reserve(calibration, events):
    rows = []
    for method, group in budgets(events).items():
        for risk, tail in group.items():
            cap = np.array([optimistic(q, tail) for q in calibration], dtype=np.int64)
            for k in (0, 25, 50, 75, 100):
                # Illustrative threshold for a 100-question batch. No simulated answers.
                m = 1 if k == 0 else k
                score = tail.threshold(100, m)
                rows.append(
                    dict(
                        method=method,
                        risk=risk,
                        requests=100,
                        exits=m,
                        threshold=score,
                        calibration=sum(len(q.length) for q in calibration),
                        ceiling_exits=int(cap[:, 0].sum()),
                        minimum_ops=int(cap[:, 1].sum()),
                    )
                )
    return rows


def main():
    check_seals(
        "VELOCITY-PLAN",
        "VELOCITY-TRAIN-PLAN",
        "VELOCITY-TRAIN-CODE",
        "VELOCITY-LAW",
        "VELOCITY-TRAIN",
        "VELOCITY-RULES",
        "VELOCITY-FIT-CODE",
        "FOLIO-INPUTS",
    )
    with (RESULTS / "folio_velocity_train.csv").open() as f:
        inventory = list(csv.DictReader(f))
    group = references("train")
    train = list(load_training(group, 0, 48, inventory))
    dev = list(load_training(group, 48, 59, inventory))
    start = perf_counter()
    gates, selection = fit_gates(train, dev)
    fit_seconds = perf_counter() - start
    print("chosen", len(gates), round(fit_seconds, 3), flush=True)
    write("choices", selection)
    count = sum(len(q.length) for q in train)
    del train
    calibration = list(load_training(group, 59, 118, inventory))
    start = perf_counter()
    events = risks(calibration, gates)
    risk_seconds = perf_counter() - start
    features = packed(gates, events)
    stage = STORE.with_suffix(".tmp")
    with stage.open("wb") as file:
        np.savez(file, **features)
    with np.load(stage, allow_pickle=False) as raw:
        roundtrip = packed(*unpacked(raw))
    if roundtrip.keys() != features.keys() or not all(
        np.array_equal(v, roundtrip[k]) for k, v in features.items()
    ):
        raise ArithmeticError("Compilation changed the gate")
    stage.replace(STORE)
    write(
        "fit",
        [
            dict(
                train=count,
                tune=sum(len(q.length) for q in dev),
                calibration=sum(len(q.length) for q in calibration),
                fit_s=fit_seconds,
                calibrate_s=risk_seconds,
                bytes=STORE.stat().st_size,
                sha256=digest(STORE.read_bytes()),
            )
        ],
    )
    write("profiles", profile("tune", dev, gates) + profile("calibrate", calibration, gates))
    write("reserve", reserve(calibration, events))
    print("calibrated", len(calibration), round(risk_seconds, 3), STORE.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
