"""Writer-side directions and group vote. Receives the contextual state matrix only."""

import numpy as np
from qa_flow import probability
from qa_head import norm
from surface_map import project
from surface_public import directions


def votes(a, weights, p):
    """Sum the soft mass of trial directions in each public region."""
    bank = p["groups"]
    mapping = np.zeros(int(bank.max()) + 1, int)
    rows, cols = np.nonzero(p["valid"])
    mapping[bank[rows, cols]] = rows
    labels = mapping[a]
    accum = np.zeros((len(a), len(bank)), np.float32)
    np.add.at(accum, (np.arange(len(a))[:, None], labels), weights)
    return accum.argmax(1)


def observe(h, m, p, d, blend=0.35, temperature=8.0):
    u, trial, err = project(h, m, p, d)
    g = votes(trial, probability(-err / temperature), p)
    x = norm((1 - blend) * directions(h, p) + blend * u)
    scores = []
    for j in range(0, len(h), 64):
        group = g[j : j + 64]
        z = np.einsum("nd,nkd->nk", x[j : j + 64], d[p["groups"][group]])
        scores.append(np.einsum("ni,nik->nk", z, p["basis"][group]))
    return g, np.concatenate(scores)
