"""Display-level observations from the two fixed proposal banks and an exact source index."""

import numpy as np

from .bluebell import terms
from .guten import check
from .mimosa_views import POLICIES
from .sycamore_display import NAMES, reading
from .sycamore_fit import METHODS
from .sycamore_probe import KINDS

REGIONS = (("prior", "base"), *((k, t) for k in KINDS for t in METHODS))
PREVIOUS = (("prior", "base"), ("copy", "gentle"), ("copy", "field"), ("copy", "exact"))
INDICES = [REGIONS.index(r) for r in PREVIOUS]
RAW = ("prior", "gentle", "field", "exact", "earlier_mean")
PANEL = (
    *RAW,
    "ridge_001",
    "ridge_01",
    "logistic_0001",
    "logistic_001",
    "tree_64",
    "tree_160",
    "fitted_mean",
)


def overlap(views, w):
    """Cumulative word overlap on the common refinement of all run boundaries."""
    m = len(views)
    starts = np.repeat(np.arange(m), [len(v) for v in views])
    runs = np.asarray([u for v in views for u in v], "i").reshape(-1, 2)
    if not len(runs):
        return np.zeros((m, m))
    edges, ix = np.unique(runs.ravel(), return_inverse=True)
    changes = np.zeros((m, len(edges)), "i")
    np.add.at(changes, (starts, ix[::2]), 1)
    np.add.at(changes, (starts, ix[1::2]), -1)
    on = np.cumsum(changes, axis=1)
    check(on.min() >= 0 and on.max() <= 1 and not on[:, -1].any())
    z = on[:, :-1].astype(float)
    out = (z * np.diff(edges)) @ z.T
    check(np.array_equal(out.diagonal(), w) and np.array_equal(out, out.T))
    return out


def agreement(r, common):
    n = len(r.views)
    w = r.shape[:, 0]
    m = len(POLICIES)
    slots = r.votes
    check(slots.shape == (len(POLICIES) + len(NAMES), 3))
    model = np.arange(len(slots)) < m
    literal = np.array([k.startswith("raw_") for k in (*POLICIES, *NAMES)])
    copy = np.array(["_copy_" in k for k in (*POLICIES, *NAMES)]) & ~model
    groups = (model, ~model, model & literal, model & ~literal, copy, ~model & ~copy)
    # Right-hand column indexes an original policy's proposal at its stated budget.
    distribution = np.stack(
        [np.bincount(v, minlength=n) / len(v) for g in groups for v in slots[g].T], axis=1
    )
    a = np.maximum(w, 1)
    u = common == w[:, None]
    pieces = [distribution]
    for x in (
        common,
        common / a[:, None],
        common / a[None, :],
        common / np.maximum(w[:, None] + w[None, :] - common, 1),
        u,
        u.T,
    ):
        pieces.append(x.astype("d", copy=False) @ distribution)
    return np.concatenate(pieces, axis=1)


def regions(bank, i):
    proposals = [reading(bank, mode, kind, i) for mode, kind in REGIONS]
    check(all(len(x) == 256 and len(y) == 256 for x, y in proposals))
    bounds, index = np.unique(np.vstack([x for x, _ in proposals]), axis=0, return_inverse=True)
    index = index.reshape(len(proposals), 256)
    mass = np.column_stack(
        [
            np.bincount(ix, weights=prob, minlength=len(bounds))
            for ix, (_, prob) in zip(index, proposals, strict=True)
        ]
    )
    check(np.allclose(mass.sum(0), 1) and (mass >= 0).all())
    return bounds, mass


def containment(views, bounds, mass):
    """Evaluate every regional probability measure on every view without truncating it."""
    n = len(views)
    grid, q = np.unique(bounds.ravel(), return_inverse=True)
    q = q.reshape(-1, 2)
    ind = np.repeat(np.arange(n), [len(v) for v in views])
    ab = np.array([r for v in views for r in v], "i").reshape(-1, 2)
    c = np.zeros((n, len(grid)), dtype="i")
    # Count covered words strictly before each requested boundary.
    for j in range(0, len(ab), 2048):
        a, b = ab[j : j + 2048].T
        words = np.minimum(np.maximum(grid[None, :] - a[:, None], 0), b[:, None] - a[:, None])
        np.add.at(c, ind[j : j + 2048], words)
    hit = c[:, q[:, 1]] - c[:, q[:, 0]]
    span = bounds[:, 1] - bounds[:, 0]
    check(hit.min() >= 0 and (hit <= span).all())
    full = (hit == span).astype("d") @ mass
    touched = (hit > 0).astype("d") @ mass
    check((full <= touched + 1e-10).all() and (touched < 1 + 1e-10).all())
    return np.column_stack((full, touched))


def geometry(r, question, common):
    w = r.shape[:, 0]
    n = len(w)
    length = np.maximum(w, 1)
    keys = terms(question)
    fraction = r.outcome.flags().astype("d").mean(0)
    # Support frequencies describe observable patterns, not how likely a label is.
    typical = r.outcome.flags().mean(1)
    rare = r.outcome.flags().T.astype("d") @ (1 - typical) / len(typical)
    overlap = []
    reuse = {}
    for d, docs in zip(r.views, r.source, strict=True):
        used = set()
        best = 0
        for p in docs:
            if p not in reuse:
                reuse[p] = terms(p) & keys
            hit = reuse[p]
            used.update(hit)
            best = max(best, len(hit))
        total = sum(b - a for a, b in d)
        large = max((b - a for a, b in d), default=0)
        extent = d[-1][1] - d[0][0] if d else 0
        overlap.append(
            (
                len(d),
                len(docs),
                large,
                large / max(total, 1),
                np.log1p(extent),
                total / max(extent, 1),
                len(used),
                best,
                len(used) / max(len(keys), 1),
                best / max(len(keys), 1),
            )
        )
    sub = common == w[:, None]
    return np.column_stack(
        (
            r.shape,
            overlap,
            sub.sum(0) / n,
            sub.sum(1) / n,
            common.mean(1) / length,
            fraction,
            rare,
            np.full(n, np.log1p(n)),
            np.full(n, np.log1p(len(typical))),
        )
    )


def features(r, bank, i, q):
    common = overlap(r.views, r.shape[:, 0])
    geom = geometry(r, q, common)
    votes = agreement(r, common)
    prob = containment(r.views, *regions(bank, i))
    x = np.column_stack((geom, votes, prob))
    p = prob[:, INDICES]
    direct = np.column_stack((p, p.mean(1)))
    check(x.shape == (len(r.views), 181) and np.isfinite(x).all())
    check((direct >= 0).all() and (direct < 1 + 1e-10).all())
    return x.astype("f"), np.minimum(direct, 1.0)
