"""Replay both sparse and both full controls, then capture every insertion without scoring."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.aspen import READERS, SAMPLES
from src.hornbeam import DEPTHS, HOME, MENU, METHODS
from src.hornbeam_device import dense, observe, store_documents
from src.hornbeam_record import CONTROLS, controls, describe, geometry, inputs
from src.poplar import FULL, layout
from src.poplar import MENU as BEFORE
from src.poplar_device import read
from src.rowan import check
from src.tulip import save
from src.velocity_store import check_seals

from .hornbeam_probe import commit, sealed
from .pine_read import models
from .poplar_grade import load


def open_inputs(stage):
    check(stage in SAMPLES)
    sealed()
    check_seals(
        "HORNBEAM-PROBE", "HORNBEAM-READ-CORE", "HORNBEAM-READ-CODE", "POPLAR-" + stage.upper()
    )
    if stage != "pilot":
        check_seals("HORNBEAM-PILOT")
    if stage == "check":
        check_seals("HORNBEAM-TUNE")
    return load(stage, "poplar", READERS, BEFORE)


def replay(nets, stage, book, prior):
    replicas = 0
    for ix, p, v, routes in geometry(stage, book, prior, DEPTHS[0]):
        path = layout(p, v, "full", 1.0)
        for k, net in enumerate(nets):
            a = read(net, p, path, "omit", "full")
            check(np.array_equal(a, prior["answer"][BEFORE.index(FULL), k, ix]))
            replicas += len(ix)
        for rate, route, _ in routes:
            a = read(nets[-1], p, route, "both", "heat")
            check(np.array_equal(a, controls(prior, rate)[ix]))
            replicas += len(ix)
    check(replicas == (1 + len(CONTROLS)) * len(prior["ask"]))
    return replicas


def run(stage, act):
    check(act in ("export", "verify"))
    book, prior = open_inputs(stage)
    nets = models(False)
    net = nets[-1]
    n, docs, *_ = inputs(stage, book, prior)
    start = clock()
    repeated = replay(nets, stage, book, prior)
    replay_seconds = clock() - start
    print(stage, "repeated", repeated, round(replay_seconds, 3), flush=True)
    records = {k: prior[k] for k in ("ask", "addr")}
    answer = np.full((len(MENU), n, 6), np.nan, dtype=prior["answer"].dtype)
    errors = np.full((len(MENU), n, 2), np.nan, "f")
    seen = np.zeros((len(MENU), n), bool)
    stats = []
    for depth in DEPTHS:
        cache, row = store_documents(net, docs, depth)
        print(stage, "store", depth, row["positions"], round(row["seconds"], 3), flush=True)
        begin = clock()
        for ix, p, _, routes in geometry(stage, book, prior, depth):
            full = dense(net, p, depth)
            mx.eval(full)
            for rate, path, patch in routes:
                baseline = controls(prior, rate)[ix]
                a, e, missing, receivers = observe(
                    net, p, path, depth, patch, cache, full, baseline
                )
                check(
                    missing.sum() == patch.removed.sum()
                    and receivers.sum() == patch.live[~patch.fallback].sum()
                )
                check(a.dtype == answer.dtype and e.dtype == errors.dtype)
                for k, method in enumerate(METHODS):
                    j = MENU.index((depth, rate, method))
                    check(not seen[j, ix].any())
                    seen[j, ix] = True
                    answer[j, ix] = a[k]
                    errors[j, ix] = e[k]
        stats.append(dict(stage=stage, **row, read_seconds=clock() - begin))
        del cache
        mx.clear_cache()
        print(stage, "depth", depth, round(clock() - begin, 3), int(seen.sum()), flush=True)
    check(seen.all())
    records.update(answer=answer, sse=errors)
    rows = describe(stage, book, prior, records)
    HOME.mkdir(exist_ok=True, parents=True)
    file = HOME / (stage + ".npz")
    check(act == "export" or file.exists())
    sha = save(file, records)
    report = dict(
        stage=stage,
        pairs=n,
        plans=len(MENU),
        reproduced=repeated,
        replay_seconds=replay_seconds,
        seconds=clock() - start,
        bytes=file.stat().st_size,
        sha256=sha,
    )
    for k, results in (("stores", stats), ("work", rows), ("reads", [report])):
        commit(f"hornbeam_{stage}_" + k, results, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
