"""Reprice every positive and recompute prior neural exposure on the two training panels."""

import hashlib
import sys

import numpy as np

from src.almond_fit import EPOCHS, schedule
from src.guten import check
from src.oregano import batch, dataset
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def run(action):
    check(action in ("export", "verify"))
    check_seals("OREGANO-INPUT-CODE", "ALMOND-ADDRESS-FIT")
    if action == "verify":
        check_seals("OREGANO-INPUTS")
    train, dev, rows = dataset()
    print("set counts", rows, flush=True)
    records = []
    for group, data in enumerate((train, dev)):
        for t in range(1, EPOCHS + 1) if group == 0 else [0]:
            order = schedule(data, None if not t else t - 1)
            m = hashlib.sha256()
            contents = hashlib.sha256()
            padded = real = 0
            counts = np.zeros(7, int)
            for ix in order:
                x, y = batch(data, ix)
                m.update(np.asarray(ix, "<i4").tobytes())
                padded += x[0].size
                valid = y[0][:, :, :, 0].any(2)
                real += int(y[0][:, :, :, 0].sum())
                counts += np.bincount(y[-1][valid], minlength=7)
                for v in x + y:
                    contents.update(v.tobytes())
            z = rows[group]
            check(
                counts.sum() == z["crops"]
                and real == z["positions"]
                and counts[2:].sum() == z["list_crops"]
            )
            if not group:
                prior = table("almond_fit_address")[t]
                check(m.hexdigest() == prior["schedule"])
                check(padded == int(prior["padded"]) and len(order) == int(prior["steps"]))
            records.append(
                dict(
                    group=z["group"],
                    epoch=t,
                    steps=len(order),
                    padded=padded,
                    positive_words=real,
                    **{f"size_{i}": int(v) for i, v in enumerate(counts)},
                    order=m.hexdigest(),
                    inputs=contents.hexdigest(),
                )
            )
    for key, v in (("oregano_inputs", rows), ("oregano_batches", records)):
        if action == "export":
            write(key, v)
        check(table(key) == [{k: str(y) for k, y in r.items()} for r in v])
        print("verified", action, key, len(v), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
