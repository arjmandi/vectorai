"""Document-level word graph from local QK attention, repeated words and source position."""

import re
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix, diags, eye

FREQUENT = set(
    """a an the in on at for that of and but if or by is as be had has this to which it so later during with their who which did was were have his her them these they he she there from under would all any at him its court said case""".split()
)
QUALIFIERS = set(
    """not no never neither unless only without except against failed denied did pending dismissed still ongoing unresolved closed alleged claimed allegations disputed challenging challenged sued ordered approved granted vacated refused rejected reversed however although subject""".split()
)
STRIP = re.compile("[^a-z0-9]")


def graph(terms, neighbors, attention, seed=None):
    """Undirected conductances, then row normalization. Random permutation is a control."""
    n = len(terms)
    nbr = np.asarray(neighbors)
    w = np.asarray(attention, float)
    if (
        n == 0
        or nbr.shape != w.shape
        or w.ndim != 2
        or len(w) != n
        or nbr.dtype.kind not in "iu"
        or nbr.min() < 0
        or nbr.max() >= n
    ):
        raise ValueError("Check addresses")
    if (w < 0.0).any() or not np.isfinite(w).all():
        raise ValueError("Invalid attention")
    row = np.repeat(np.arange(n), w.shape[1])
    link = coo_matrix((w.ravel(), (row, nbr.ravel())), shape=(n, n)).tocsr()
    # Allow a local connection past the boundaries of a transformer context.
    edges = np.arange(n - 1)
    local = coo_matrix((np.full(len(edges), 0.075), (edges, edges + 1)), shape=(n, n)).tocsr()
    entries = defaultdict(list)
    for i, term in enumerate(terms):
        t = STRIP.sub("", term.lower())
        if len(t) >= 4 and t not in FREQUENT:
            entries[t].append(i)
    p = []
    q = []
    for occurrences in entries.values():
        p += occurrences[:-1]
        q += occurrences[1:]
    rep = coo_matrix((np.full(len(p), 0.22), (p, q)), shape=(n, n)).tocsr()
    raw = 0.5 * link + local + rep
    adj = raw + raw.T + eye(n, format="csr") * 0.075
    if seed is not None:
        perm = np.random.default_rng(seed).permutation(n)
        adj = adj[perm][:, perm]
    degree = np.asarray(adj.sum(1)).ravel()
    return (diags(1.0 / degree) @ adj).tocsr(), degree


def diffuse(p, x, alpha=0.64, tol=1.0e-3, steps=32):
    if not 0.0 <= alpha < 1.0 or tol < 0.0 or steps < 0:
        raise ValueError("Invalid diffusion setting")
    x = np.asarray(x, float)
    if p.shape != (len(x), len(x)) or not np.isfinite(x).all():
        raise ValueError("Invalid forcing")
    z = x
    for t in range(steps + 1):
        next_z = (1.0 - alpha) * x + alpha * (p @ z)
        gap = float(np.max(np.abs(next_z - z))) / (1.0 - alpha)
        if gap <= tol or t == steps:
            return z, gap, t
        z = next_z
    raise ArithmeticError("Unreachable")


def context(terms, adj, mass, raw, head, seed=None, steps=32):
    p, d = graph(terms, adj, mass, seed)
    # Force with document roles and measured per-head attention/value magnitudes.
    values = np.column_stack([raw, head])
    centered = values - values.mean(0)
    forcing = np.clip(centered / (values.std(0) + 0.015), -6.0, 6.0)
    z, gap, t = diffuse(p, forcing, steps=steps)
    h = np.column_stack([z, np.log(d)])
    return h, dict(gap=gap, steps=t, edges=p.nnz)
