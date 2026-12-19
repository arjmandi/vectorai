"""Trace order through the fixed nonlinear equation, without learning any new parameters."""

import time

import numpy as np

from .book_roots import check, stamp
from .book_roots_read import actual_limit, rank

RHO = 0.45
W = np.array([0.70, 0.10, 0.10, 0.10], np.float32).astype("d")
EPS = 1e-10
ORIGINAL = ("cosine", "weighted", "analytic_limit")
ADDED = (
    "clip_only",
    "raw_linear",
    "clip_linear",
    "raw_zero",
    "clip_zero",
    "raw_one",
    "clip_one",
    "raw_limit",
)
STEPS = (
    ("packing", "cosine", "unpacked"),
    ("clip_single", "clip_only", "cosine"),
    ("neighbors", "raw_linear", "cosine"),
    ("clip_weighted", "clip_linear", "raw_linear"),
    ("weight_rounding", "weighted", "clip_linear"),
    ("saturation", "clip_zero", "clip_linear"),
    ("update_rounding", "once", "clip_zero"),
    ("iterate", "analytic_limit", "clip_zero"),
    ("solve_rounding", "fixed24", "analytic_limit"),
    ("generator", "generated33", "analytic_limit"),
    ("net_packed", "generated33", "cosine"),
    ("net_unpacked", "generated33", "unpacked"),
    ("one_shift", "clip_one", "analytic_limit"),
    ("clip_zero", "clip_zero", "raw_zero"),
    ("clip_one", "clip_one", "raw_one"),
    ("clip_limit", "analytic_limit", "raw_limit"),
    ("unbounded_shift", "raw_one", "raw_limit"),
    ("unbounded_saturation", "raw_zero", "raw_linear"),
    ("unbounded_iteration", "raw_limit", "raw_zero"),
)


def transform(single, edges, shift):
    """Reuse an address's contribution across all its incoming edges for a common shift."""
    check(np.isfinite(single).all() and -1 <= shift <= 1 and W.sum() <= 1)
    return np.tanh(single.astype("d") + RHO * shift)[:, edges] @ W


def lower(upper, lower0):
    """Tighten a lower bound using the local derivative on [z,1]."""
    rate = RHO * (1.0 - np.clip(lower0, 0, 1) ** 2)
    return np.maximum(-1.0, 1 - (1 - upper) / (1 - rate) - EPS)


def screen(base, edges, k):
    """Evaluate every address once and solve the surviving equations to the reference tolerance."""
    n, m = base.shape
    check(0 < k < m and edges.shape == (m, 4))
    check(edges.min() >= 0 and edges.max() < m and np.all(abs(base) <= 2.5))
    tic = time.perf_counter()
    u = transform(base, edges, 1)
    lo = lower(u, 0)
    for _ in range(2):
        lo = lower(u, lo)
    upper = np.minimum(1, u + EPS)
    cut = np.partition(lo, m - k, axis=1)[:, m - k]
    q, p = np.nonzero(upper >= cut[:, None])
    t1 = time.perf_counter()
    vals = actual_limit(base[q[:, None], edges[p]], W)
    widths = np.bincount(q, minlength=n)
    check(widths.min() >= k)
    offsets = np.r_[0, np.cumsum(widths)]
    ids, margins = [], []
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        sl = slice(start, end)
        order = np.argsort(-vals[sl], kind="stable")
        keep = order[:k]
        ids.append(p[sl][keep])
        next_best = vals[sl][order[k]] if len(order) > k else -np.inf
        # The best pruned value is bounded by the largest discarded upper bound.
        omitted = upper[i, upper[i] < cut[i]]
        if omitted.size:
            next_best = max(omitted.max(), next_best)
        margins.append(vals[sl][keep[-1]] - next_best)
    t2 = time.perf_counter()
    return (
        np.stack(ids),
        lo,
        upper,
        widths,
        np.array(margins),
        (t1 - tic, t2 - t1),
    )


def bounds(book, c, edges, reference, ordering, k):
    ids, lo, upper, widths, margins, elapsed = screen(c, edges, k)
    check((lo <= reference).all() and (reference <= upper).all())
    check((ordering[:, :k] == ids).all())
    n, m = reference.shape
    order = np.argsort(-reference, axis=1, kind="stable")
    two = np.take_along_axis(reference, order[:, k - 1 : k + 1], axis=1)
    dif = two[:, 0] - two[:, 1]
    near = margins <= 2 * EPS
    check(np.all(margins <= dif + EPS))
    stats = dict(
        book=book,
        k=k,
        questions=n,
        addresses=m,
        total=n * m,
        survivors=widths.sum(),
        min_survive=widths.min(),
        max_survive=widths.max(),
        boundary_near=near.sum(),
        reference_near=(dif <= 2 * EPS).sum(),
        unordered_mismatch=(np.sort(ids, axis=1) != np.sort(order[:, :k], axis=1)).any(1).sum(),
        ordered_mismatch=(ids != order[:, :k]).any(1).sum(),
        all_tanh_52=4 * 52 * n * m,
        screened_tanh_52=n * m + 4 * 52 * widths.sum(),
        ordered_hash=stamp(dict(ids=ids)),
        min_gap=dif.min(),
        min_lower_slack=(reference - lo).min(),
        min_upper_slack=(upper - reference).min(),
    )
    timer = dict(book=book, k=k, filter=elapsed[0], refine=elapsed[1])
    return stats, timer


def alternatives(b, score, bias, edges):
    n, m = score.shape
    check(np.array_equal(edges[:, 0], np.arange(m)))
    scale = (score - score.mean(-1, keepdims=True)) / np.maximum(score.std(-1, keepdims=True), 1e-5)
    raw = 0.65 * scale
    c = np.clip(raw, -2.5, 2.5)
    check(np.array_equal(bias, c[:, edges]))
    ids = np.broadcast_to(np.arange(m, dtype="i"), score.shape)
    proof, timings = [], []
    table, checks = {}, []

    def store(name, arr):
        check(arr.shape == (n, m) and np.isfinite(arr).all() and name not in table)
        z = rank(ids, arr, m)
        checks.append(
            dict(
                book=b,
                name=name,
                n=n,
                m=m,
                clipped_high=(raw > 2.5).sum(),
                clipped_low=(raw < -2.5).sum(),
                top_clipped=(raw.max(1) > 2.5).sum(),
                several_clipped=((raw > 2.5).sum(1) >= 4).sum(),
                score_sha=stamp(dict(x=arr)),
                order_sha=stamp(dict(z=z)),
            )
        )
        table[name] = z

    store("cosine", score)
    store("weighted", bias @ W.astype("f"))
    store("clip_only", c)
    for name, a in (("raw", raw), ("clip", c)):
        store(name + "_linear", a[:, edges].astype("d") @ W)
        store(name + "_zero", transform(a, edges, 0.0))
        store(name + "_one", transform(a, edges, 1.0))
        tic = time.perf_counter()
        z = actual_limit(a[:, edges], W)
        reference_seconds = time.perf_counter() - tic
        if name == "raw":
            store("raw_limit", z)
        else:
            store("analytic_limit", z)
            for k in (3, 32):
                fact, t = bounds(b, c, edges, z, table["analytic_limit"], k)
                proof.append(fact)
                timings.append(dict(**t, all_roots=reference_seconds))

    keys = ORIGINAL + ADDED
    check(len(set(keys)) == len(keys) and set(table) == set(keys))
    return (
        dict(labels=np.array(keys), orders=np.stack([table[k] for k in keys])),
        checks,
        proof,
        timings,
    )
