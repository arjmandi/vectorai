"""Frozen-feature preparation. No reader-side use of the input states."""

import numpy as np
from qa_flow import probability
from qa_head import norm
from surface_map import project
from surface_observe import votes
from surface_public import directions


def prepare(h, m, p, d, blend=0.35, temperature=4.0):
    # Reuse the ferry representation, retaining the continuous direction for extra planes.
    u, a, e = project(h, m, p, d)
    g = votes(a, probability(-e / temperature), p)
    x = norm((1.0 - blend) * directions(h, p) + blend * u)
    scores = []
    for j in range(0, len(h), 64):
        group = g[j : j + 64]
        z = np.einsum("nd,nkd->nk", x[j : j + 64], d[p["groups"][group]])
        scores.append(np.einsum("ni,nik->nk", z, p["basis"][group]))
    return g, np.concatenate(scores), x
