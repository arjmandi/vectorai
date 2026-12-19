"""Repeat full-precision evidence acquisition with the one-epoch weights."""

import sys
from itertools import islice
from time import perf_counter as clock

import numpy as np

from src.caraway import TEST, TRAIN, records
from src.caraway_features import pages
from src.caraway_rank import LIMIT, located, observation
from src.caraway_reader import BOUNDARY, WordReader, collect, network
from src.cumin_read import check_lengths, new_values, path, read, verify_samples
from src.cumin_train import read_rows, restore
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .caraway_read import bundles, candidates, replay_capture
from .common import write


def run(which, action):
    import torch

    check(which in (TRAIN, TEST) and action in ("export", "verify"))
    check_seals(
        "CARAWAY-READ-CODE",
        "CARAWAY-READ-" + which.upper(),
        "CARAWAY-RANKINGS",
        "CARAWAY-OBSERVATIONS",
        "CUMIN-TRAIN-CODE",
        "CUMIN-TRAINED",
        "CUMIN-READ-PLAN",
        "CUMIN-READ-CODE",
    )
    key = "read_" + which
    originals = records(key)
    if action == "verify":
        check_seals("CUMIN-READ-" + which.upper())
        logged = read_rows(key)
        check(len(logged) == len(originals))
    torch.use_deterministic_algorithms(True)
    z = WordReader()
    net = restore(network())
    t = clock()
    out = []
    total = 0
    rerun = 0
    for r, w, m in bundles():
        check(r["shard"] == w["shard"] == m["shard"])
        if r["split"] != which:
            continue
        d = observation(w)
        ranks = located(m)
        queue = pages(r)
        for block, offset in enumerate(range(0, int(r["n"]), BOUNDARY)):
            row = originals[len(out)]
            check(
                (r["shard"], block, offset) == (row["shard"], int(row["block"]), int(row["offset"]))
            )
            base = replay_capture(row)
            buf = list(islice(queue, BOUNDARY))
            samples = []
            for j, (s, k, _) in enumerate(buf):
                if k != "excluded":
                    samples.extend(
                        candidates(z, offset + j, s, d, ranks, offset, block == 0 and j < 2)
                    )
            fingerprint = verify_samples(base, samples)
            f = path(r["shard"], block)
            if action == "export":
                if f.exists():
                    with np.load(f) as data:
                        new_values(base, dict(data))
                    h = digest(f)
                else:
                    values, _ = collect(net, samples, len(buf) * LIMIT)
                    delta = check_lengths(base, values)
                    new_values(base, delta)
                    h = save(f, delta)
                observed = dict(row, sha=h, bytes=f.stat().st_size, inputs=fingerprint)
            else:
                observed = logged[len(out)]
                check(
                    observed["inputs"] == fingerprint and int(observed["bytes"]) == f.stat().st_size
                )
                check(all(observed[k] == v for k, v in row.items() if k not in ("sha", "bytes")))
            x = read(observed, base)
            if action == "verify" and block == 0:
                prior, _ = collect(net, samples, len(buf) * LIMIT)
                check(all(np.array_equal(prior[k], x[k]) for k in x))
                rerun += len(samples)
            total += len(samples)
            out.append(observed)
            if block % 2 == 0:
                print(
                    which,
                    row["shard"],
                    block,
                    len(out),
                    total,
                    rerun,
                    round(clock() - t, 3),
                    flush=True,
                )
        check(next(queue, None) is None)
    check(len(out) == len(originals) and total == sum(int(r["reads"]) for r in originals))
    if action == "export":
        write("cumin_" + key, out)
    print("verified", which, action, len(out), total, rerun, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
