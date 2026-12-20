"""An alternative lexical projection receiving only reconstructed states and public assets."""

from time import perf_counter as clock

import numpy as np
from inverse_front import optimize, row_sse
from surface_map import project
from surface_public import context, embeddings, nearest


def revise(h, m, p, d):
    if m.training or not np.isfinite(h).all():
        raise ValueError("Invalid input or model")
    start = clock()
    u, _, _ = project(h, m, p, d)
    first = nearest(u, d)
    proposal, history = optimize(h, m, p, first, policy="both")
    # Retain the published choice unless a zero-residual alternative is demonstrated.
    accepted = history["final_sse"] == 0 and history["initial_sse"] > 0
    chosen = proposal if accepted else first
    check = context(m, embeddings(m)[chosen])
    actual = float(row_sse(h, check).sum())
    if actual != (history["final_sse"] if accepted else history["initial_sse"]):
        raise ValueError("Non-reproducible lift")
    elapsed = clock() - start
    return chosen, dict(
        accepted=bool(accepted),
        changed=int((first != chosen).sum()),
        resulting_sse=actual,
        seconds=elapsed,
        attempt=history,
    )
