"""Whole-book ceilings and paired comparisons for the original and additional intervals."""

import numpy as np

from .guten import WIDTHS, check
from .yarrow_views import FIELDS, STAGES

PANELS = ("strict", "additional", "combined")
BARRIERS = ("absent", "too_long", "too_costly", "outside_menu", "cannot_nest", "missed_choice")


def differences(scores, weights, primary, mask):
    """Collapse identical columns within the comparator pool, preserving all book sums."""
    n, m, w = scores.shape
    check(weights.shape[1] == n and mask.shape == (m,) and mask.any() and w == 3)
    check(weights.min() >= 0 and np.all(weights.sum(1) == n))
    reference = np.flatnonzero(mask)
    matrix = scores[:, mask].reshape(n, -1)
    # Keep one representative for every unique across-book count vector.
    # Per-width labels are resolved separately. The mean is from the same
    # member at all three widths and cannot be assembled post hoc.
    values = np.concatenate((matrix, scores[:, mask].sum(2)), axis=1)
    mine = np.column_stack([scores[:, primary], scores[:, primary].sum(1)])
    scale = 100 / np.array([30 * n] * 3 + [90 * n])
    effects = (weights @ mine.astype("d")) * scale
    best = np.empty_like(effects)
    leaders = []
    distinct = []
    for j in range(4):
        v = values[:, j : matrix.shape[1] : 3] if j < 3 else values[:, matrix.shape[1] :]
        ids = np.unique(
            np.ascontiguousarray(v.T).view(np.dtype((np.void, n * v.itemsize))).ravel(),
            return_index=True,
        )[1]
        distinct.append(len(ids))
        leaders.append(reference[v.sum(0).argmax()])
        z = np.ascontiguousarray(v[:, ids], dtype="d")
        for a in range(0, len(weights), 512):
            best[a : a + 512, j] = (weights[a : a + 512] @ z).max(1) * scale[j]
    return effects, best, leaders, distinct


def compare(scores, part, mode, primary, names, control, ordered, draws=10000):
    n, m, z = scores.shape
    seed = 281219 + n
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=draws)])
    check(m == len(names) and not control[primary] and ordered[primary] and z == 3)
    for k, mask in (("direct", control), ("ordered", control & ordered)):
        x, y, leaders, distinct = differences(scores, weights, primary, mask)
        gap = x - y
        lo, hi = np.quantile(gap[1:], [0.025, 0.975], axis=0)
        radius = np.quantile(np.abs(gap[1:, :3] - gap[0, :3]).max(1), 0.95)
        for j, w in enumerate((*WIDTHS, "mean")):
            yield dict(
                part=part,
                mode=mode,
                against=k,
                n=30 * n,
                books=n,
                width=w,
                controls=int(mask.sum()),
                patterns=distinct[j],
                policy=names[primary],
                rival=names[leaders[j]],
                mine=x[0, j],
                best=y[0, j],
                delta=gap[0, j],
                lo=lo[j],
                hi=hi[j],
                joint_lo=gap[0, j] - radius if j < 3 else "",
                joint_hi=gap[0, j] + radius if j < 3 else "",
                seed=seed,
                draws=draws,
            )


def panel(part, pack):
    n = {"val": 16, "test": 60}[part]
    ids = pack["names"]
    control = pack["control"]
    ordered = pack["ordered"]
    primary = int(pack["primary"])
    count = pack["count"]
    summaries = pack["summary"]
    panels, tests = [], []
    check(control.sum() == 16236 and control.dtype.kind == ordered.dtype.kind == "b")
    check(count.shape == (n, 2, 20295, 3) and summaries.shape == (n, 2, len(FIELDS), 3))
    check((count >= 0).all() and (count.sum(1) <= 30).all())
    check((summaries >= 0).all() and (summaries <= 30).all())
    check(np.array_equal(summaries[:, :, 5], count[:, :, primary]))
    check((count[:, :, ordered] <= summaries[:, :, 4:5]).all())
    check((count <= summaries[:, :, 3:4]).all())
    check((summaries[:, :, 1:6] <= summaries[:, :, :5]).all())
    check((summaries[:, 0, 0] + summaries[:, 1, 0] <= 30).all())
    for i, mode in enumerate(PANELS):
        h = summaries[:, i].astype(np.int64) if i < 2 else summaries.sum(1, dtype=np.int64)
        if i == 2:
            h[:, 10:] = summaries[:, 0, 10:]
        z = count[:, i] if i < 2 else count.sum(1)
        evaluated = 30 * n if i != 1 else int(summaries[:, 1, 0, 0].sum())
        # For strict vs combined all questions are evaluated. The additional
        # component is a contribution in the full denominator, with no second
        # charge for the same source misses.
        for j, w in enumerate(WIDTHS):
            items = h.sum(0)[:, j]
            losses = -np.diff(np.r_[evaluated, items[: len(STAGES)]])
            check((losses >= 0).all() and losses.sum() + items[5] == evaluated)
            panels.append(
                dict(
                    part=part,
                    mode=mode,
                    width=w,
                    n=30 * n,
                    accounted=evaluated,
                    **dict(zip(FIELDS, items, strict=True)),
                    **dict(zip(BARRIERS, losses, strict=True)),
                    best_direct=z[:, control, j].sum(0).max(),
                    best_nested=z[:, control & ordered, j].sum(0).max(),
                )
            )
        tests.extend(compare(z, part, mode, primary, ids, control, ordered))
    return dict(stages=panels, paired=tests)
