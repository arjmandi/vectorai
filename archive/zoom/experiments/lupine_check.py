"""Continue from the sealed coefficients and quantify sensitivity to the training cap."""

import hashlib
import sys
from itertools import batched

import numpy as np

from src.data import CACHE, RESULTS
from src.guten import check
from src.lupine_answer import COLUMNS, TAGS, models, predict, validate
from src.lupine_check import refine, sensitivity
from src.lupine_inputs import samples
from src.lupine_model import METHODS, WIDTH
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lupine_fit import inputs
from .lupine_read import restore, stamp

F = RESULTS / "lupine_refined.npz"


def path(part):
    check(part in ("val", "eval"))
    return CACHE / f"lupine-{part}-refined.npz"


def corrected():
    check_seals("LUPINE-REFINED")
    check(digest(F) == table("lupine_stationarity")[0]["sha"])
    with np.load(F) as z:
        check(tuple(z) == METHODS)
        return dict(fixed=np.zeros(WIDTH), **dict(z))


def read(part):
    check_seals("LUPINE-" + part.upper() + "-REFINED")
    f = path(part)
    check(digest(f) == table(f"lupine_{part}_sensitivity")[0]["sha"])
    with np.load(f) as z:
        return validate(dict(z), SIZES[part][0])


def generate(part, coef):
    digest = hashlib.sha256()
    outputs = []
    err = 0.0
    for i, group in enumerate(batched(samples(part), 32)):
        for p, _, _ in group:
            stamp(digest, p)
        data, high = predict(group, coef)
        outputs.append(data)
        err = max(err, high)
        if i % 50 == 0:
            print("processed", part, i, flush=True)
    data = {t: np.concatenate([a[t] for a in outputs]) for t in outputs[0]}
    data.update(
        records=np.array(digest.hexdigest()), tags=np.array(TAGS), columns=np.array(COLUMNS)
    )
    return validate(data, SIZES[part][0]), err


def write_or_check(key, rows, action):
    if action == "export":
        write(key, rows)
    check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", action, key, len(rows), flush=True)


def run(stage, action):
    check(stage in ("fit", "val", "eval") and action in ("export", "verify", "replay"))
    check_seals("LUPINE-CHECK-PLAN", "LUPINE-CHECK-CODE", "LUPINE-ANSWER", "LUPINE-READ-CODE")
    if stage == "fit":
        check(action != "replay")
        old = models()
        if action == "verify":
            corrected()
        p, stats = inputs(False)
        check(all(str(v) == table("lupine_inputs")[0][k] for k, v in stats.items()))
        coefs = {}
        rows = []
        for mode, original in zip(METHODS, table("lupine_models"), strict=True):
            coefs[mode], row = refine(p, old[mode], mode, True)
            check(original["model"] == mode and float(original["objective"]) == row["before"])
            print("refined", mode, row, flush=True)
            rows.append(row)
        sha = save(F, coefs)
        write_or_check("lupine_stationarity", [dict(**r, sha=sha) for r in rows], action)
        return
    old = restore(stage)
    f = path(stage)
    if action != "export":
        data = read(stage)
    if action != "replay":
        data, err = generate(stage, corrected())
        check(err < 1e-10)
        save(f, data)
    sha = digest(f)
    rows = [dict(part=stage, **r, sha=sha) for r in sensitivity(old, data)]
    write_or_check("lupine_" + stage + "_sensitivity", rows, action)


if __name__ == "__main__":
    run(*sys.argv[1:])
