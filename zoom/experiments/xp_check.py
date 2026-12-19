"""Verify the frozen checkpoint on controlled masks and real prompts before the full run."""

import sys
import time

import numpy as np

from src.scope_pair import check, lock, save, stamp
from src.xp_data import HOME, PARTS, SETTINGS, emit, read
from src.xp_model import CPU, LEVELS, Apple, alternate, compare, flatten, probes, verified

from .xp_tokens import lines

BASE = HOME / "reference.npz"
PINS = (*SETTINGS, "XPROVENCE-INPUT-CODE", "XPROVENCE-LAYOUT", "XPROVENCE-MODEL-CODE")


def samples():
    return list(probes({k: lines(k) for k in PARTS}))


def cpu(samples, mode):
    net = CPU()
    results = []
    tensors = {}
    for name, (ids, mask) in samples:
        y = flatten(net(ids, mask), mask)
        z = flatten(net(alternate(ids, mask), mask), mask)
        drift = max(float(np.max(abs(y[k] - z[k]))) for k in y)
        check(drift < 1.0e-6, drift)
        tensors.update({name + "_" + k: x for k, x in y.items()})
        results.append(
            dict(
                case=name,
                rows=len(ids),
                width=ids.shape[1],
                visible=int(mask.sum()),
                masked=int((~mask).sum()),
                sdpa=int(ids.shape[1] > 2048),
                masked_drift=drift,
                output=stamp(y),
            )
        )
        print(mode, name, ids.shape, "drift", drift, flush=True)
    save(BASE, tensors, mode)
    return results


def apple(samples, level):
    net = Apple(level)
    references = read("reference")
    results = []
    with np.load(BASE, allow_pickle=False) as z:
        for i, (name, (ids, mask)) in enumerate(samples):
            ref = {k: z[name + "_" + k] for k in ("rank", "token")}
            check(name == references[i]["case"] and stamp(ref) == references[i]["output"])
            out = flatten(net(ids, mask), mask)
            repeated = flatten(net(ids, mask), mask)
            other = flatten(net(alternate(ids, mask), mask), mask)
            measures = compare(level, out, repeated, other, ref)
            row = dict(
                level=level,
                case=name,
                rows=len(ids),
                width=ids.shape[1],
                visible=int(mask.sum()),
                **measures,
                output=stamp(out),
            )
            results.append(row)
            print(level, name, ids.shape, measures["pass_all"], measures["probability"], flush=True)
    return results


def run(stage, mode):
    check(mode in ("export", "verify") and stage in ("reference", *LEVELS))
    lock(*PINS)
    verified()
    if stage != "reference":
        lock("XPROVENCE-REFERENCE")
    inputs = samples()
    t = time.perf_counter()
    if stage == "reference":
        table = cpu(inputs, mode)
    else:
        table = apple(inputs, stage)
    emit(stage, table, mode)
    print(
        stage,
        mode,
        len(table),
        round(time.perf_counter() - t, 3),
        sum(int(r.get("pass_all", 1)) for r in table),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
