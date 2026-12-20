"""Verify whole-forward reconstruction on two previously failed development examples."""

import resource
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from inverse_repair import solve
from scope_sources import prepare
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_write import shared

from common import save_json


def main():
    t0 = clock()
    m, tok, p, d, *_ = shared()
    m.requires_grad_(False)
    docs, _ = prepare(tok)
    cases = []
    for i in [1, 2]:
        raw = docs["dev"][i]["original"]
        h = context(m, embeddings(m)[raw])
        t = clock()
        _, _, base = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
        pre = clock() - t
        for kind in ("linear", "adjoint"):
            y, log = solve(h, m, p, base, kind)
            wrong = np.flatnonzero(y != raw)
            stats = dict(
                i=i,
                kind=kind,
                pre_s=pre,
                n=len(raw),
                old_errors=int((base != raw).sum()),
                errors=len(wrong),
                remaining=wrong.tolist(),
                **log,
            )
            cases.append(stats)
            print(
                i,
                kind,
                stats["errors"],
                log["final_sse"],
                [a["accepted"] for a in log["attempts"]],
                flush=True,
            )
    save_json(
        ROOT / "inverse-demo.json",
        dict(
            cases=cases,
            elapsed_s=clock() - t0,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
