"""Recheck each tight-tolerance fallback. Do not select one solver per example."""

import csv
import sys
import time

import numpy as np

from src.data import RESULTS
from src.passage_paths import Paths, solve
from src.path_certificate import check
from src.path_project import corrective

from .common import write
from .path_envelope import EPS, KINDS, first, inputs


def fallback(p, v, q, c, eps, mode):
    t = time.perf_counter()
    law = Paths(p, v, q)
    if mode == "affine":
        for result in corrective(law, c, eps, 128):
            proof, moves, peak, energy = result
    else:
        correct = int(mode)
        for state in solve(law, c, steps=128, correct=correct):
            proof = check(state, c)
            if proof.maximum <= eps:
                break
        moves = -1
        peak = state.round + 1
        energy = state.slope @ state.credit
    return dict(
        method=mode,
        updates=proof.step,
        slack=proof.maximum,
        ok=int(proof.maximum <= eps),
        moves=moves,
        basis=peak,
        squared_norm=energy,
        seconds=time.perf_counter() - t,
    )


def run(part):
    records = []
    totals = []
    eps = EPS[0]
    with (RESULTS / f"path_design_{part}.csv").open() as f:
        sizes = {int(r["book"]): int(r["n"]) for r in csv.DictReader(f)}
    with np.load(RESULTS / f"envelope_{part}_24.npz") as f:
        scores = f["pooled"]
    rng = np.random.default_rng(1282)
    modes = ("affine", "128", "512")
    for kind, values in zip(KINDS, scores, strict=True):
        steps, err = first(values, eps)
        pos = 0
        for j, n in sizes.items():
            idx = np.flatnonzero(err[pos : pos + n] > eps)
            if len(idx):
                p, v, q, c = inputs(j)
                for i in idx:
                    for m in rng.permutation(modes):
                        row = fallback(p[i], v[i], q[i], c[kind][i], eps, str(m))
                        records.append(
                            dict(book=j, item=i, kind=kind, eps=eps, initial=err[pos + i], **row)
                        )
            pos += n
        assert pos == len(err)
        for m in modes:
            rows = [r for r in records if r["kind"] == kind and r["method"] == m]
            done = err <= eps
            assert len(rows) == len(err) - done.sum()
            final = np.r_[err[done], [r["slack"] for r in rows]]
            totals.append(
                dict(
                    kind=kind,
                    eps=eps,
                    n=pos,
                    method=m,
                    restart=len(rows),
                    miss=int(sum(final > eps)),
                    max_error=final.max(),
                    mean_all=(steps.sum() + sum(r["updates"] for r in rows)) / pos,
                    max_restart=max((r["updates"] for r in rows), default=0),
                    seconds=sum(r["seconds"] for r in rows),
                )
            )
    write(f"envelope_{part}_project", totals)
    write(f"envelope_{part}_project_items", records)


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        assert phase in ("val", "test")
        run(phase)
