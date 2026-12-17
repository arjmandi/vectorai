"""Diagnose batch boundaries in a fixed projection using random synthetic query states."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.beacon import require
from src.cypress import Buffer
from src.gather import Map
from src.velocity_store import check_seals

from .common import write


def compare(op, seed, n, width):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 384)).astype("f2")
    order = np.arange(width, n, width)
    pieces = np.split(x, order)
    baseline = op.forward(x, True)
    local = tuple(
        np.concatenate(y) for y in zip(*(op.forward(a, True) for a in pieces), strict=True)
    )
    with ThreadPoolExecutor(1) as pool:
        stream = Buffer(op, pool)
        position = 0
        assembled = []
        for i, chunk in enumerate(pieces):
            stream.offer(chunk)
            while position <= i and len(pieces[position]) <= stream.available():
                assembled.append(stream.take(len(pieces[position])))
                position += 1
        stream.finish()
        while position < len(pieces):
            assembled.append(stream.take(len(pieces[position])))
            position += 1
        stream.complete()
    out = tuple(np.concatenate(y) for y in zip(*assembled, strict=True))
    require(
        all(a.tobytes() == b.tobytes() for a, b in zip(baseline, out, strict=True)),
        "Projection mismatch",
    )
    v, g = [a != b for a, b in zip(baseline, local, strict=True)]
    edge = np.zeros(n, bool)
    edge[np.r_[order, n] - 1] = True
    return dict(
        seed=seed,
        n=n,
        width=width,
        blocks=len(pieces),
        vectors=np.count_nonzero(v),
        gates=np.count_nonzero(g),
        end=np.count_nonzero(g & edge),
        inside=np.count_nonzero(g & ~edge),
        max_vector=np.max(abs(baseline[0] - local[0])),
        max_gate=np.max(abs(baseline[1] - local[1])),
        stream_vectors=0,
        stream_gates=0,
    )


def run():
    check_seals("CYPRESS-PLAN", "CYPRESS-CORE", "CYPRESS-CHECK-CODE")
    op = Map()
    rows = [
        compare(op, 651277 + n, n, w)
        for n in (257, 1587, 4095, 4096, 4097, 8200, 24766)
        for w in (128, 129, 1507, 2048, 4095, 4096)
    ]
    write("cypress_check", rows)
    print(
        "trials",
        len(rows),
        "drift",
        sum(r["gates"] for r in rows),
        "inside",
        sum(r["inside"] for r in rows),
        "stream",
        sum(r["stream_gates"] for r in rows),
    )


if __name__ == "__main__":
    run()
