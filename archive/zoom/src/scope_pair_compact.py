"""Read the seven sealed records without evidence addresses or raw source rows."""

import numpy as np

from .response_audit import BINS, CAP, normalized, probability
from .scope_pair import SOLVERS, TIMES, WRITERS, check
from .scope_pair_teacher import Output, batches

READERS = (
    "exact",
    "isolated",
    "a_only",
    "b_only",
    *(f"{key}@{solver}" for key in WRITERS for solver in SOLVERS),
)
METHODS = (*READERS, "centroid", "passage")
ENERGY = (
    "total",
    "absolute_error",
    "difference",
    "difference_error",
    "magnitude",
    "alignment",
    "isolation_error",
    "isolation_alignment",
    "solver_absolute",
    "solver_difference",
)
SIDES = ((0, 1), (0, 2), (3, 1))


def weight(gap, table):
    """Interpolate the unnormalized archived values and divide out the gain at zero."""
    if table is None:
        return np.exp(-gap)
    u = gap * ((BINS - 1) / CAP)
    np.minimum(u, BINS - 1, out=u)
    ix = u.astype(np.int32)
    np.minimum(ix, BINS - 2, out=ix)
    u -= ix
    lo = table[ix]
    hi = table[ix + 1]
    hi -= lo
    hi *= u
    lo += hi
    return lo


def compact(q, plain, docs, sizes, table, block=256, second=False):
    """Calculate mass either by explicit sum or by the probability at a maximum."""
    check(len(docs) == len(sizes) == 2 and min(sizes) > 0)
    if table is not None:
        check(table.shape == (BINS,) and table[0] > 0)
    gain = np.log(table[0]) if table is not None else 0.0
    ans = Output.allocate(2, len(q), plain, q.shape[1])
    for side, (m, n) in enumerate(zip(docs, sizes, strict=True)):
        k, b, v = m.k, m.b, m.v
        check(all(x.dtype == np.float64 for x in (k, b, v)))
        for s, values in batches(q, plain, block):
            base = (q[s] @ k.T) * (1.0 / np.sqrt(k.shape[1]))
            for i, t in enumerate(TIMES):
                score = base * t + b
                high = score.max(axis=1)
                gap = high[:, None] - score
                if second:
                    w = probability(gap, table)
                    top = w[np.arange(len(gap)), score.argmax(axis=1)]
                    z = high - np.log(top)
                    if values:
                        ans.y[i, side, s] = w @ v
                else:
                    w = weight(gap, table)
                    norm = w.sum(axis=1)
                    z = high + np.log(norm) - gain
                    if values:
                        ans.y[i, side, s] = (w @ v) / norm[:, None]
                ans.z[i, side, s] = z - np.log(n)
    return ans.verify()


def mismatch(a, b):
    e = [float(np.max(np.abs(x - y))) for x, y in ((a.y, b.y), (a.z, b.z))]
    check(max(e) < 1.0e-8, e)
    return dict(max_y=e[0], max_z=e[1])


def choose(out, left=0, right=1):
    if left == 0 and right == 1:
        return Output(out.y[:, :2], out.z[:, :2])
    return Output(out.y[:, [left, right]], out.z[:, [left, right]])


def local(out):
    """Symmetric pairs have the same midpoint as the global pair."""
    a, b, c, d = range(4)

    def swap(x):
        return np.stack(((x[:, a] + x[:, d]) * 0.5, (x[:, b] + x[:, c]) * 0.5), axis=1)

    return Output(swap(out.y), swap(out.z))


def statistics(layout, ref, iso, pred, direct):
    """Additive in heads and questions, separate scalar and vector energies."""

    def rows(r, focal, p, d):
        def dot(x, y):
            return layout.totals(np.einsum("tkc,tkc->tk", x, y))

        def sq(x):
            return dot(x, x)

        def both(x):
            return sq(x[:, 0]) + sq(x[:, 1])

        def diff(x):
            return x[:, 0] - x[:, 1]

        a = diff(r)
        b = diff(p)
        c = diff(focal)
        x = np.stack(
            (
                both(r),
                both(p - r),
                sq(a),
                sq(b - a),
                sq(b),
                dot(a, b),
                sq(b - c),
                dot(b, c),
                both(p - d),
                sq(b - diff(d)),
            ),
            axis=1,
        )
        check(x.shape == (len(TIMES), len(ENERGY), layout.n) and np.isfinite(x).all())
        return x

    args = (ref, iso, pred, direct)
    return np.stack(
        (rows(*(t.y for t in args)), rows(*(t.z[:, :, : layout.plain, None] for t in args))), axis=1
    )


def controls(q, docs, second=False):
    """Independent cosine scores using plain and completed prompts. No source owner."""
    check(len(docs) == 2 and len(q) % 4 == 0)

    def cosine(target):
        if second:
            return (target @ q.T).T / (
                np.maximum(np.linalg.norm(q, axis=1), 1.0e-8)[:, None]
                * np.maximum(np.linalg.norm(target, axis=1), 1.0e-8)[None, :]
            )
        return normalized(q) @ normalized(target).T

    mean = np.stack([cosine(d["centroid"][None])[:, 0] for d in docs])
    top = np.stack([cosine(d["hidden"]).max(axis=1) for d in docs])
    return np.stack((mean, top)).reshape(2, 2, -1, 4)
