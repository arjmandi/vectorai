"""Did an inaccurate direction, a missed subset, or a stale gradient cause the failure?"""

import resource
from time import perf_counter as clock

from angular_bias import angular, inputs
from inverse_front import optimize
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
        _, _, base = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
        for policy in ("filter", "prefix"):
            for kind in ("adjoint", "linear"):
                y, log = optimize(h, m, p, base, kind, steps=1, policy=policy)
                errors = int((y != raw).sum())
                cases.append(dict(i=i, kind=kind, policy=policy, n=len(h), errors=errors, **log))
                print(i, policy, kind, errors, log["calls"], log["final_sse"], flush=True)
    save_json(
        ROOT / "front-demo.json",
        dict(
            cases=cases,
            elapsed_s=clock() - t0,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
