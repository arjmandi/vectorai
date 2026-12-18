"""Run one frozen reader across all admitted page locations. Preserve the earlier address order."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.almond_net import fingerprint, initial
from src.almond_read import (
    MODES,
    blocks,
    collect,
    differences,
    key,
    path,
    reopen,
    replay,
    restored,
    stem,
)
from src.caraway import TEST, TRAIN
from src.caraway_reader import captured
from src.cumin_read import read
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .almond_pieces import seal as crop_seal
from .almond_train import load, seal
from .common import write


def reader(mode):
    seal()
    crop_seal()
    check_seals("ALMOND-PIECES", "ALMOND-READ-CODE")
    if mode == "origin":
        net, w = initial(mx.float16)
        return net, fingerprint(w)
    net, row = load(mode)
    return net, row["weights"]


def run(mode, which, action):
    check(which in (TRAIN, TEST) and mode in MODES and action in ("export", "verify"))
    net, w = reader(mode)
    label = stem(mode) + "_read_" + which
    if action == "verify":
        check_seals("ALMOND-" + mode.upper() + "-READ-" + which.upper())
        logged = table(label)
    start = clock()
    out = []
    seen = rerun = 0
    inputs = table("almond_pieces_" + which)
    for (a, b), c in zip(blocks(which), inputs, strict=True):
        check(key(a) == key(c) and b["inputs"] == c["inputs"])
        prior = captured(a)
        samples = replay(prior, reopen(c, "pieces"), b["inputs"])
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
        compare = differences(read(b, prior), x)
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
