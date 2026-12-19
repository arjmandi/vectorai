"""Audit gradients before fitting. Only local observations enter a view."""

import sys
from time import perf_counter as clock

import numpy as np

from src.bluebell import LEVELS
from src.guten import check
from src.lantana import catalogue, fingerprint, positions, relative
from src.lantana_field import ERRORS, STATS, mixed, weights
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .lantana_inputs import PARTS, compare
from .lantana_read import observed
from .lilac_inputs import requests


def restrictions(question, d, c, z):
    vis = d.restrict(positions(c))
    return z[relative(c)], weights(vis, question)


def compute(rows, observations):
    masks, ptr, _, logits = observations
    displays, codes, addresses = catalogue(rows)
    check(np.array_equal(codes, masks) and np.array_equal(ptr, addresses))
    n = len(rows)
    count = np.asarray([[int(c).bit_count() for c in row] for row in codes], "i")
    out = {k: np.full((n, 4, d), np.nan, "d") for k, d in STATS.items()}
    error = np.full((n, 4, len(ERRORS)), np.nan, "d")
    for m in np.unique(count):
        u, v = np.where(count == m)
        limit = min(1024, 32768 // (1 << int(m)))
        for start in range(0, len(u), limit):
            i, j = u[start : start + limit], v[start : start + limit]
            packed = [
                restrictions(
                    rows[a].question, displays[a], codes[a, b], logits[ptr[a] : ptr[a + 1]]
                )
                for a, b in zip(i, j, strict=True)
            ]
            x, w = (np.stack(z) for z in zip(*packed, strict=True))
            r, e = mixed(int(m), x, w)
            for k, values in r.items():
                out[k][i, j] = values
            error[i, j] = e
    repeat = masks[:, 1:] == masks[:, :-1]
    for v in [*out.values(), error]:
        check(np.isfinite(v).all() and np.array_equal(v[:, 1:][repeat], v[:, :-1][repeat]))
    return count, out, error


def results(part, count, out, error):
    stats = []
    n = len(count)
    for j, width in enumerate(LEVELS):
        column = count[:, j]
        for m in [-1, *np.unique(column)]:
            use = (column == m) if m >= 0 else np.ones(n, bool)
            err = error[use, j]
            high = err.max(0)
            mean = err.mean(0)
            stats.append(
                dict(
                    part=part,
                    width=width,
                    m=m,
                    n=int(use.sum()),
                    differs=int((err[:, 2] > 1e-10).sum()),
                    integrals_differ=int((err[:, 3] > 1e-10).sum()),
                    **{"max_" + k: v for k, v in zip(ERRORS, high, strict=True)},
                    **{"avg_" + k: v for k, v in zip(ERRORS, mean, strict=True)},
                )
            )
    fingerprints = [
        dict(part=part, block=k, n=n, dimensions=d, entries=out[k].size, sha=fingerprint(out[k]))
        for k, d in STATS.items()
    ]
    return stats, fingerprints


def create(part, cmd):
    check(part in PARTS and cmd in ("export", "verify"))
    check_seals("LANTANA-FIELD-PLAN", "LANTANA-FIELD-CORE", "LANTANA-FIELD-CODE")
    if cmd == "verify":
        check_seals("LANTANA-" + part.upper() + "-FIELD")
    start = clock()
    count, out, error = compute(requests(part), observed(part))
    for k, data in zip(("errors", "features"), results(part, count, out, error), strict=True):
        name = "lantana_" + part + "_" + k
        if cmd == "export":
            write(name, data)
        for d, r in zip(data, table(name), strict=True):
            compare(d, r)
        print(name, cmd, len(data), round(clock() - start, 3), flush=True)
    return count, out


if __name__ == "__main__":
    create(*sys.argv[1:])
