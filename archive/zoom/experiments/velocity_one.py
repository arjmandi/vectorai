"""Reproduce the calibration on single-row BLAS operations and price the ordered risks."""

import csv
from time import perf_counter

import numpy as np

from src.folio_data import digest
from src.folio_handles import references
from src.velocity_fit import PLANS, RISKS
from src.velocity_risk import Tail
from src.velocity_store import HOME, check_seals
from src.velocity_window import Mode, calibrate, key, rebuild

from .velocity_select import RESULTS, load_models, load_training, write

DEST = HOME / "per_request.npz"


def training(start, stop):
    with (RESULTS / "folio_velocity_train.csv").open() as f:
        inventory = list(csv.DictReader(f))
    return list(load_training(references("train"), start, stop, inventory))


def read_tails():
    check_seals("VELOCITY-ONE", "VELOCITY-LIVE-CODE")
    with (RESULTS / "velocity_service.csv").open() as f:
        (r,) = list(csv.DictReader(f))
    if digest(DEST.read_bytes()) != r["sha256"]:
        raise ArithmeticError("Wrong per-request thresholds")
    with np.load(DEST, allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def quantiles(events, data):
    results = []
    for m in PLANS:
        for a in RISKS:
            base = Tail.from_stories(events[m], a)
            for k in ("any", "first", "prefix"):
                spec = Mode("replay", m, k, a)
                tail = rebuild(data, spec)
                for n in (10, 15, 20, 100):
                    for exits in sorted(set([1, n // 4, n // 2, n * 3 // 4, n])):
                        b = base.threshold(n, exits)
                        v = tail.threshold(n, exits)
                        results.append(
                            dict(
                                method=m,
                                risk=a,
                                kind=k,
                                n=n,
                                exits=exits,
                                batch_threshold=b,
                                threshold=v,
                                difference=(v - b if np.isfinite(b) and np.isfinite(v) else ""),
                                batch_events=len(base.scores),
                                events=len(tail.scores),
                                payload=data[key(m, k, a)].nbytes + data["sizes"].nbytes,
                                finite=int(np.isfinite(v)),
                            )
                        )
    return results


def main():
    check_seals(
        "VELOCITY-TRAIN",
        "VELOCITY-FIT",
        "VELOCITY-LIVE-PLAN",
        "VELOCITY-LIVE-CODE",
        "VELOCITY-RULES",
        "VELOCITY-LAW",
    )
    models, original = load_models()
    cohort = training(59, 118)
    start = perf_counter()
    data, audit = calibrate(cohort, models, original)
    time = perf_counter() - start
    stage = DEST.with_suffix(".tmp")
    with stage.open("wb") as file:
        np.savez(file, **data)
    with np.load(stage, allow_pickle=False) as recovered:
        if set(recovered.files) != set(data) or any(
            not np.array_equal(a, recovered[k]) for k, a in data.items()
        ):
            raise ArithmeticError("Wrong archived calibration")
    stage.replace(DEST)
    write(
        "service",
        [
            dict(
                n=sum(len(q.length) for q in cohort),
                articles=len(cohort),
                seconds=time,
                bytes=DEST.stat().st_size,
                sha256=digest(DEST.read_bytes()),
                numpy=np.__version__,
            )
        ],
    )
    write("row_check", audit)
    write("thresholds", quantiles(original, data))
    print("checked", len(cohort), round(time, 4), len(audit), flush=True)
    for r in audit:
        if r["coverage"] or r["letters"] or max(r["scores"], r["logits"], r["max_wrong"]) > 1e-7:
            raise ArithmeticError("Investigate one-row mismatch")


if __name__ == "__main__":
    main()
