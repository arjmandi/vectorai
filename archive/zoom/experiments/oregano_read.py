"""Measure four roles at original page locations. Neither answer labels nor later grades are inputs."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.almond_read import (
    blocks,
    differences,
    key,
    replay,
)
from src.almond_read import reopen as pieces
from src.caraway import TEST, TRAIN
from src.caraway_reader import captured
from src.cumin_read import read
from src.guten import check
from src.oregano import ARMS
from src.oregano_read import collect, outer, path, reopen, restored
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .almond_pieces import seal as crop_seal
from .common import write
from .oregano_pilot import seal
from .oregano_train import load


def reader(mode):
    seal()
    crop_seal()
    check_seals(
        "ALMOND-PIECES",
        "ALMOND-READ-CODE",
        "OREGANO-READ-PLAN",
        "OREGANO-READ-CODE",
        "OREGANO-ANSWER-PLAN",
        "OREGANO-ZOOM-PLAN",
    )
    net, row = load(mode)
    return net, row["weights"]


def run(mode, which, action):
    check(which in (TRAIN, TEST) and mode in ARMS and action in ("export", "verify"))
    net, w = reader(mode)
    label = "oregano_" + mode + "_read_" + which
    if action == "verify":
        check_seals("OREGANO-" + mode.upper() + "-READ-" + which.upper())
        logged = table(label)
    start = clock()
    out = []
    seen = rerun = 0
    inputs = table("almond_pieces_" + which)
    for (a, b), c in zip(blocks(which), inputs, strict=True):
        check(key(a) == key(c) and b["inputs"] == c["inputs"])
        prior = captured(a)
        samples = replay(prior, pieces(c, "pieces"), b["inputs"])
        f = path(a, mode)
        if action == "export":
            values = collect(net, prior, samples)
            h = save(f, values)
            row = dict(c, sha=h, bytes=f.stat().st_size, weights=w)
        else:
            row = logged[len(out)]
            check(
                row["weights"] == w
                and all(row[k] == v for k, v in c.items() if k not in ("sha", "bytes"))
            )
        prediction = reopen(row, mode)
        x = restored(prior, prediction)
        check(x["score"].shape[0] == int(a["words"]) and len(samples) == int(a["reads"]))
        if action == "verify" and int(a["block"]) == 0:
            alt = collect(net, prior, samples)
            check(all(np.array_equal(alt[k], v) for k, v in prediction.items()))
            rerun += len(samples)
        compare = differences(read(b, prior), outer(prior, x))
        if action == "export":
            row.update(compare)
        check(all(str(row[k]) == str(v) for k, v in compare.items()))
        out.append(row)
        seen += len(samples)
        if len(out) % 10 == 1:
            print(
                mode,
                which,
                len(out),
                len(inputs),
                seen,
                rerun,
                round(clock() - start, 2),
                mx.get_peak_memory(),
                flush=True,
            )
    check(seen == sum(int(c["reads"]) for c in inputs))
    if action == "export":
        write(label, out)
    check(table(label) == [{k: str(v) for k, v in row.items()} for row in out])
    print(
        "verified",
        label,
        seen,
        rerun,
        sum(int(r["changed"]) for r in out),
        round(clock() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
