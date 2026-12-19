"""Inspect simultaneous price certificates independent of all evidence labels."""

import argparse
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.passage_paths import Paths, solve
from src.path_certificate import check

from .common import write
from .hop_data import titles
from .path_design import STORE
from .volume_data import full

EPS = (0.001, 0.005, 0.01)
MAIN = 0.005
KINDS = ("count", "word")


def inputs(j):
    with np.load(STORE / f"signals-{j}.npz") as f:
        p, v, q, ids = (f[k] for k in ("p", "v", "q", "ids"))
    size = np.array([len(d.split()) for d in full(j)["docs"]])
    return p, v, q, {"count": np.ones(p.shape), "word": size[ids].astype("d")}


def probe(j, limit):
    p, v, q, types = inputs(j)
    raw = np.zeros((len(KINDS), len(p), limit + 1))
    pooled = np.zeros_like(raw)
    blocks = np.zeros_like(pooled, dtype="i")
    for pos, (name, cost) in enumerate(types.items()):
        assert name == KINDS[pos]
        for i in range(len(p)):
            law = Paths(p[i], v[i], q[i])
            for s in solve(law, cost[i], 1, steps=limit):
                proof = check(s, cost[i])
                k = s.round
                if proof.maximum > proof.raw + 1e-8:
                    raise ArithmeticError("Weaker certificate")
                raw[pos, i, k] = proof.raw
                pooled[pos, i, k] = proof.maximum
                blocks[pos, i, k] = len(proof.rates)
            # If no further step is possible, carry forward this answer.
            for table in (raw, pooled, blocks):
                table[pos, i, k + 1 :] = table[pos, i, k]
    return raw, pooled, blocks


def first(scores, eps):
    success = scores <= eps
    visits = np.where(success.any(1), success.argmax(1), scores.shape[1] - 1)
    return visits, scores[np.arange(len(scores)), visits]


def summarize(raw, pooled, blocks):
    steps = []
    adaptive = []
    for j, key in enumerate(KINDS):
        for name, series in (("ordered", raw[j]), ("pooled", pooled[j])):
            for tol in EPS:
                rounds, residual = first(series, tol)
                opened = blocks[j, np.arange(len(rounds)), rounds]
                adaptive.append(
                    dict(
                        kind=key,
                        proof=name,
                        eps=tol,
                        n=len(rounds),
                        mean=rounds.mean(),
                        median=np.median(rounds),
                        p95=np.quantile(rounds, 0.95),
                        last=int(rounds.max()),
                        miss=int(np.sum(residual > tol)),
                        max_error=residual.max(),
                        immediate=int((rounds == 0).sum()),
                        first=int((rounds <= 1).sum()),
                        blocks=opened.mean() if name == "pooled" else 0,
                    )
                )
                for k, err in enumerate(series.T):
                    steps.append(
                        dict(
                            kind=key,
                            proof=name,
                            eps=tol,
                            n=len(err),
                            round=k,
                            miss=int(np.sum(err > tol)),
                            worst=err.max(),
                            mean=err.mean(),
                        )
                    )
    return steps, adaptive


def run(part, limit):
    if part not in ("val", "test") or not 1 <= limit <= 128:
        raise ValueError("Check phase and round limit")
    tag = f"envelope_{part}_{limit}"
    out = []
    book = []
    times = []
    for j in titles(part):
        t = time.perf_counter()
        values = probe(j, limit)
        cost = time.perf_counter() - t
        out.append(values)
        _, a = summarize(*values)
        book.extend([{**r, "book": j} for r in a])
        times.append(dict(book=j, n=values[0].shape[1], seconds=cost))
        print(
            j,
            round(cost, 2),
            [
                (r["kind"], r["miss"], round(r["mean"], 2))
                for r in a
                if r["proof"] == "pooled" and r["eps"] == MAIN
            ],
            flush=True,
        )
    raw, pooled, blocks = (np.concatenate(seq, axis=1) for seq in zip(*out, strict=True))
    np.savez_compressed(RESULTS / (tag + ".npz"), raw=raw, pooled=pooled, blocks=blocks)
    steps, adaptive = summarize(raw, pooled, blocks)
    write(tag, adaptive)
    write(tag + "_fixed", steps)
    write(tag + "_by_book", book)
    write(tag + "_work", times)
    a = pd.DataFrame(steps)
    cols = a[(a.proof == "pooled") & (a.eps == MAIN)]
    print(
        cols.sort_values(["kind", "miss", "round"]).groupby("kind").head(1).to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("parts", choices=["val", "test"], nargs="+")
    a.add_argument("--limit", type=int, default=24)
    opt = a.parse_args()
    for part in opt.parts:
        run(part, opt.limit)
