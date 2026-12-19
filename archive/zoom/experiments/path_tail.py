"""Continue only unresolved certificates, without changing the tolerance or scorer."""

import csv
import sys
import time

import numpy as np

from src.data import RESULTS
from src.path_certificate import release

from .common import write
from .hop_data import titles
from .path_envelope import EPS, KINDS, first, inputs


def extend(part, limit=24, extra=128):
    if part not in ("val", "test") or not 1 <= limit < extra <= 128:
        raise ValueError("Check limits")
    with np.load(RESULTS / f"envelope_{part}_{limit}.npz") as f:
        scores = f["pooled"]
    with (RESULTS / f"path_design_{part}.csv").open() as f:
        sizes = {int(r["book"]): int(r["n"]) for r in csv.DictReader(f)}
    out = []
    tails = []
    for tag, a in zip(KINDS, scores, strict=True):
        for tol in EPS:
            visits, err = first(a, tol)
            cases = int(np.sum(err > tol))
            pos = 0
            elapsed = 0.0
            for j in titles(part):
                n = sizes[j]
                chosen = np.flatnonzero(err[pos : pos + n] > tol)
                if len(chosen):
                    p, v, q, c = inputs(j)
                    for i in chosen:
                        t = time.perf_counter()
                        proof, ok = release(p[i], v[i], q[i], c[tag][i], extra, tol, True)
                        dt = time.perf_counter() - t
                        elapsed += dt
                        assert proof.step > limit or not ok
                        tails.append(
                            dict(
                                kind=tag,
                                eps=tol,
                                book=j,
                                item=i,
                                before=err[pos + i],
                                steps=proof.step,
                                worst=proof.maximum,
                                ok=int(ok),
                                seconds=dt,
                            )
                        )
                        visits[pos + i] = proof.step
                        err[pos + i] = proof.maximum
                pos += n
            assert pos == len(err)
            out.append(
                dict(
                    kind=tag,
                    eps=tol,
                    n=pos,
                    initial_misses=cases,
                    miss=int((err > tol).sum()),
                    max_error=max(err),
                    mean=visits.mean(),
                    p95=np.quantile(visits, 0.95),
                    maximum=visits.max(),
                    restarted_seconds=elapsed,
                )
            )
    write(f"envelope_{part}_tail", out)
    if tails:
        write(f"envelope_{part}_extended", tails)
    print(out, flush=True)


if __name__ == "__main__":
    for panel in sys.argv[1:]:
        extend(panel)
