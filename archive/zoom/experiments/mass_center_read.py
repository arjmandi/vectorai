"""Recenter without any passage or answer labels. Keep question projections private."""

import csv
import sys
import time

import numpy as np

from src.mass_center import CAP, TITLES, average, emit, movement, trial
from src.scope_pair import (
    OUT,
    QUESTIONS,
    ROOT,
    SOLVERS,
    WRITERS,
    check,
    encoded,
    lock,
    save,
    sha,
    stamp,
)

DEST = ROOT / "tmp" / "mass_center"
PINS = (
    "MASS-CENTER-PLAN",
    "MASS-CENTER-CODE",
    "RAYS-INPUTS",
    "RAYS-READY",
    "RAYS-RESULTS",
    "SCOPE-PAIR-ENCODED",
    "SCOPE-PAIR-WRITTEN",
    "SCOPE-PAIR-OBSERVED",
)


def column(x, h):
    check(x.ndim == 2 and x.shape[1] == 384 and h in range(12))
    return np.ascontiguousarray(x[:, h * 32 : (h + 1) * 32], dtype="d")


def scope():
    from src.tangent import Memory

    from .response_io import tables
    from .scope_pair_read import records

    docs = [encoded(k) for k in ("a", "b")]
    archive = encoded("queries")
    q, ptr = archive["q"], archive["ptr"]
    check(len(ptr) == 4 * QUESTIONS + 1 and len(q) == 185984)
    bank = tables()
    methods = ("exact", *WRITERS)

    def inputs(h):
        store = records(h)
        for i, doc in enumerate(docs):
            k = column(doc["k"], h)
            m = Memory(k, np.zeros(len(k)), column(doc["v"], h))
            yield i, 0, m, len(k), {"direct": None}
            for j, name in enumerate(WRITERS, 1):
                yield (
                    i,
                    j,
                    store[name][i],
                    len(k),
                    {"direct": None, **{s: bank[s] for s in SOLVERS[1:]}},
                )

    return q, ptr, methods, 2, inputs


def titles():
    from src.rays_data import FOLDER, VOLUMES, archive, original, queries
    from src.tangent_data import load

    with (OUT / "rays_inputs.csv").open() as f:
        rows = {r["name"]: r for r in csv.DictReader(f)}
    for book in VOLUMES:
        for tag in ("k", "v", "queries"):
            path = archive(book, tag)
            r = rows[path.name]
            check(int(r["bytes"]) == path.stat().st_size and r["sha256"] == sha(path))
    data = queries()
    check(len(data.ptr) == 407 and len(data.q) == 10912)
    with np.load(OUT / "rays_panels.npz", allow_pickle=False) as z:
        check(np.array_equal(z["lengths"], np.diff(data.ptr)))
        check(np.array_equal(np.array(VOLUMES)[z["owner"]], data.owner))

    def inputs(h):
        for i, book in enumerate(VOLUMES):
            m = original(book, h).cast("d")
            yield i, 0, m, len(m.k), {"direct": None}
            items = load(FOLDER / f"fit-{book}-{h:02d}.npz")
            for j, name in enumerate(TITLES[1:], 1):
                item = items[name].cast("d")
                check(len(item.k) == 256)
                yield i, j, item, len(m.k), {"direct": None}

    return data.q, data.ptr, TITLES, len(VOLUMES), inputs


def process(tag, source, partial=False):
    q, ptr, methods, n, inputs = source()
    use_mean = tag == "scope"
    check(use_mean or tag == "titles")
    pick = np.rint(np.linspace(0, len(q) - 1, 19)).astype(int)
    check(len(np.unique(pick)) == 19)
    size = len(methods) * n
    shifts = np.zeros((len(methods), n, len(ptr) - 1))
    alt = np.zeros_like(shifts)
    means = []
    centers = []
    trials = []
    pools = []
    for h in range(1 if partial else 12):
        asks = column(q, h)
        means.append(average(asks, ptr))
        u = np.full((len(methods), n, 32), np.nan)
        for i, j, m, base, tables in inputs(h):
            check(np.isnan(u[j, i]).all())
            shift, info = trial(asks[pick], m, base, tables)
            u[j, i] = shift
            trials.extend(dict(sample=tag, head=h, side=i, memory=methods[j], **r) for r in info)
        check(np.isfinite(u).all())
        centers.append(u)
        a, b, error = movement(asks, ptr, u.reshape(size, 32), use_mean)
        shifts += a.T.reshape(shifts.shape)
        alt += b.T.reshape(alt.shape)
        pools.append(
            dict(
                sample=tag, head=h, n=len(q), prompts=len(ptr) - 1, movements=a.size, maximum=error
            )
        )
        print(tag, h, "checked", len(trials), "sums", round(error, 15), flush=True)
    if use_mean:
        shifts /= len(means)
        alt /= len(means)
    vectors = np.concatenate(means, axis=1)
    shift = np.concatenate(centers, axis=2)
    # Check the concatenated 384-dimensional formula on all rows.
    third = (shift @ vectors.T) / np.sqrt(32.0)
    if use_mean:
        third /= len(means)
    else:
        third *= np.diff(ptr)
    max_gap = max(np.max(abs(shifts - alt)), np.max(abs(shifts - third)))
    check(max_gap < CAP)
    return (
        dict(correction=shifts, replica=alt, query=vectors, translation=shift),
        trials,
        pools,
        max_gap,
    )


def run(mode):
    check(mode in ("export", "verify"))
    lock(*PINS)
    DEST.mkdir(parents=True, exist_ok=True)
    meta, checks, summaries, watches = [], [], [], []
    for name, get in (("titles", titles), ("scope", scope)):
        start = time.perf_counter()
        values, info, pools, maximum = process(name, get)
        path = DEST / f"{name}.npz"
        duration = time.perf_counter() - start
        save(path, values, mode)
        meta.append(
            dict(
                sample=name,
                checks=len(info),
                corrections=values["correction"].size,
                maximum=maximum,
                sha=sha(path),
                digest=stamp(values),
            )
        )
        watches.append(dict(sample=name, seconds=duration))
        checks.extend(info)
        summaries.extend(pools)
    check(len(checks) == 12 * 2 * (4 * len(TITLES) + 2 * (1 + len(WRITERS) * len(SOLVERS))))
    emit("audit", checks, mode)
    emit("pool", summaries, mode)
    emit("read", meta, mode)
    emit("time_" + mode, watches, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
