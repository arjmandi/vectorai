"""Control readers see the entire library as a single inventory, without source hints."""

import argparse
import time

import numpy as np

from src.index import BM
from src.library_search import SIZE

from .clock_edition import sorted_prefix
from .common import write
from .library_fit import path
from .library_route import HOME, original
from .library_scores import term
from .volume_data import titles


def bank(part, key):
    arrays = []
    for j in titles(part):
        with np.load(path(j)) as a:
            arrays.append(a["d_" + key])
    return np.vstack(arrays)


def direct(d, s):
    return s @ d.T


def rrf(acc, ranks, value=1.0, constant=60):
    # Stable ranks, scored from rank 1 to the end of the inventory.
    rows = np.arange(len(acc))[:, None]
    acc[rows, ranks] += value / (constant + np.arange(1, ranks.shape[1] + 1))


def combined(votes, k=SIZE):
    result = {}
    out = np.zeros_like(votes[0], "f")
    for i, channel in enumerate(votes):
        rrf(out, np.argsort(-channel, axis=1, kind="stable"))
        if i > 0:
            result[f"rrf{i + 1}"] = sorted_prefix(out, k)
    return result


def flat_path(part, stress):
    return HOME / f"flat_{term(part, stress)}.npz"


def controls(part, stress):
    docs, qs, _ = original(part, stress)
    with np.load(HOME / f"queries-{term(part, stress)}.npz") as a:
        q = dict(a)
    start = time.perf_counter()
    bm = BM([v for rows in docs for v in rows])
    lex = time.perf_counter()
    matrices = {k: bank(part, k) for k in ("bge", "sse")}
    ready = time.perf_counter()
    print("Index", lex - start, ready - lex, flush=True)
    stats = []
    ranked = []
    for base in range(0, len(qs), 32):
        end = min(len(qs), base + 32)
        row = dict(batch=base, n=end - base)
        scores = {}
        res = {}
        for name in ("bm", "bge", "sse", "raw"):
            t0 = time.perf_counter()
            if name == "bm":
                x = bm.score(qs[base:end])
            else:
                x = direct(matrices["bge" if name == "raw" else name], q[name][base:end])
            scores[name] = x
            res[name] = sorted_prefix(x, SIZE)
            row[name] = time.perf_counter() - t0
        start = time.perf_counter()
        res.update(combined(list(scores.values())))
        row["rank_all"] = time.perf_counter() - start
        stats.append(row)
        ranked.append(res)
    np.savez(flat_path(part, stress), **{k: np.vstack([v[k] for v in ranked]) for k in ranked[0]})
    print("Queries", len(qs), time.perf_counter() - ready, flush=True)
    write(f"library_flat_{term(part, stress)}", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("val", "test"))
    p.add_argument("--masked", action="store_true")
    args = p.parse_args()
    controls(args.part, args.masked)
