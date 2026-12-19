"""Compute directional targets on the four training groups. Raw scores stay local."""

import sys
import time

import numpy as np

from src.net import Net
from src.rowan import channels, check, response
from src.rowan_data import FIT, HOME, Source, destination, digest
from src.rowan_field import reference
from src.velocity_store import check_seals

from .common import write


def capture(net, split):
    source = Source.make(split)
    n = len(source.ask)
    total = source.ptr[-1]
    result = np.full((total, 5), np.nan, dtype="f2")
    n_words = n_padded = n_same = 0
    worst = 0.0
    err = drift = 0.0
    calls = 0
    t = time.perf_counter()
    for j, ix in enumerate(source.order()):
        pack = source.batch(ix)
        v, logit, attention, g = reference(net, pack)
        h = channels(g, attention, pack.doc)
        check(np.isfinite(logit).all() and np.isfinite(g).all() and np.all(h >= 0))
        loc, indices = source.index(ix, pack)
        check(np.isnan(result[indices]).all())
        result[indices, :2] = logit[loc]
        result[indices, 2:] = h[loc]
        if source.prior is not None:
            v0 = source.prior[indices].astype("f")
            delta = np.abs(logit[loc] - v0)
            previous = np.zeros_like(logit)
            previous[loc] = v0
            n_same += int(
                np.sum((pack.choose(logit)[:, 1:3] == pack.choose(previous)[:, 1:3]).all(1))
            )
            worst = max(worst, float(delta.max()))
            err += float(delta.sum(dtype=float))
        drift = max(drift, float(np.abs(response(logit, pack.doc)[0] - v).max()))
        n_words += int(pack.bill.sum())
        n_padded += int(pack.ids.size)
        calls += 1
        if j % 100 == 0:
            print(split, j, n_words, time.perf_counter() - t, flush=True)
    wall = time.perf_counter() - t
    check(
        n_words == int(source.lengths.sum())
        and np.isfinite(result).all()
        and not result[source.ptr[:-1], 2:].any()
    )
    z = np.add.reduceat(result[:, 2:].astype(float), source.ptr[:-1], axis=0)
    rounding = float(np.abs(z - 1).max())
    check(rounding < 0.001 and drift < 0.001)
    file = destination(split)
    memory = dict(ptr=source.ptr, question=source.ask, doc=source.addr, value=result)
    if file.exists():
        with np.load(file) as old:
            check(all(np.array_equal(old[k], v) for k, v in memory.items()))
    else:
        tmp = file.with_suffix(".temporary.npz")
        np.savez(tmp, **memory)
        tmp.replace(file)
    row = dict(
        split=split,
        pairs=n,
        questions=n // 2,
        articles=len(set(source.title)),
        tokens=n_words,
        padded=n_padded,
        words=total - n,
        batches=calls,
        precision="half",
        compared=int(source.prior is not None),
        same=n_same,
        max_error=worst,
        mean_error=err / (2.0 * total),
        conservation=rounding,
        score_drift=drift,
        elapsed=wall,
        bytes=file.stat().st_size,
        sha256=digest(file),
    )
    print(split, n, n_same, rounding, worst, wall, flush=True)
    write(f"rowan_field_{split}", [row])


def run(split):
    check(split in ("pilot", "tune", *FIT))
    check_seals(
        "ROWAN-PLAN",
        "ROWAN-CORE",
        "ROWAN-FIELD",
        "ROWAN-CAPTURE-CODE",
        "ROWAN-AUDIT-GPU",
        "DISTILL",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    capture(Net("reader"), split)


if __name__ == "__main__":
    run(sys.argv[1])
