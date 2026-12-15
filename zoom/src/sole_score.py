"""Scoring only. Neither topic reuse nor group denominators enter the reader."""

import numpy as np

PANELS = ("all", "shared", "unique", "multiple", "contradiction", "cue")


def audit(marked, tag, guess, cue, displays):
    m = np.asarray(marked)
    show = np.asarray(displays)
    present = np.asarray(tag) != 0
    if (
        m.ndim != 2
        or not m.size
        or show.ndim != 3
        or not show.size
        or m.dtype != bool
        or show.dtype != bool
        or show.shape[-1] != len(m)
        or present.shape != (m.shape[1],)
        or np.shape(guess) != present.shape
        or np.shape(cue) != (len(m),)
        or np.asarray(cue).dtype != bool
        or not np.array_equal(m.any(0), present)
    ):
        raise ValueError("Check annotation or display shape")
    reused = m[m.sum(1) > 1].any(0)
    private = present & ~reused
    groups = np.stack((present, reused, private, m.sum(0) > 1, tag == 2, m[cue].any(0)))
    full = ~((~show) @ m)
    accurate = full & (guess == tag) & present
    scores = accurate.astype(np.int64) @ groups.T.astype(np.int64)
    assert np.array_equal(scores[..., 1] + scores[..., 2], scores[..., 0])
    return groups.sum(1), scores, private


def choose(curves, candidates, reference):
    """Meet an aggregate floor, then protect the worse improvement in the two groups."""
    scores = np.asarray(curves, float)
    ref = np.asarray(reference, float)
    a = np.asarray(candidates, float)
    if (
        scores.ndim != 2
        or scores.shape[1] != 3
        or not scores.size
        or ref.shape != (2, 3)
        or a.shape != (len(scores),)
        or not np.isfinite(a).all()
        or not np.isfinite(ref).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Require rows for aggregate and two disjoint groups")
    eligible = scores[:, 0] >= ref[:, 0].max() - 0.01 - 1e-12
    if eligible.any():
        ids = np.flatnonzero(eligible)
        increment = np.min(scores[ids, 1:] - ref[:, 1:].min(0), axis=1)
        return int(ids[np.lexsort((a[ids], -scores[ids, 0].round(12), -increment.round(12)))[0]])
    gap = np.max(ref[:, 1:].max(0) - scores[:, 1:], axis=1)
    return int(np.lexsort((a, gap.round(12), -scores[:, 0].round(12)))[0])


def report(n, scores, names, draws, caps, contrasts, population):
    """Resample documents together, with fractional credit for the fixed comparator mix."""
    n = np.asarray(n, float)
    a = np.asarray(scores, float)
    if (
        n.shape != (len(a), len(PANELS))
        or a.shape != (len(n), len(names), len(caps), len(PANELS))
        or draws.shape[1] != len(n)
        or (a < 0).any()
        or (a > n[:, None, None, :] + 1e-9).any()
    ):
        raise ValueError("Incompatible panel")
    a = np.concatenate((a, a.mean(axis=2, keepdims=True)), axis=2)
    if (n.sum(0) == 0).any():
        raise ValueError("Absent panel")
    rate = a.sum(0) / n.sum(0)
    num = draws @ n
    scores_out = []
    for i, method in enumerate(names):
        for j, k in enumerate((*caps, "average")):
            for z, group in enumerate(PANELS):
                scores_out.append(
                    dict(
                        population=population,
                        method=method,
                        cap=k,
                        group=group,
                        n=int(n[:, z].sum()),
                        correct=a[:, i, j, z].sum(),
                        score=rate[i, j, z],
                    )
                )
    diffs = []
    for method, ref in contrasts:
        u, v = names.index(method), names.index(ref)
        d = a[:, u] - a[:, v]
        total = (draws @ d.reshape(len(d), -1)).reshape(len(draws), d.shape[1], d.shape[2])
        for z, group in enumerate(PANELS):
            valid = num[:, z] > 0
            boot = total[valid, :, z] / num[valid, z, None]
            q = np.quantile(boot, [0.0125, 0.025, 0.975, 0.9875], axis=0)
            for j, k in enumerate((*caps, "average")):
                diffs.append(
                    dict(
                        population=population,
                        method=method,
                        control=ref,
                        cap=k,
                        group=group,
                        n=int(n[:, z].sum()),
                        first=rate[u, j, z],
                        reference=rate[v, j, z],
                        difference=rate[u, j, z] - rate[v, j, z],
                        lower=q[0, j],
                        lo=q[1, j],
                        hi=q[2, j],
                        upper=q[3, j],
                        draws=len(boot),
                    )
                )
    return scores_out, diffs


def reliability(pred, target, method):
    p, y = np.asarray(pred, float), np.asarray(target, float)
    if (
        p.ndim != 1
        or not p.size
        or p.shape != y.shape
        or not np.all((0 <= p) & (p <= 1))
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Require probability forecasts and binary targets")
    group = np.minimum((10 * p).astype(int), 9)
    for i in [*range(10), "all"]:
        indices = group == i if i != "all" else np.ones(len(y), bool)
        if indices.any():
            yield dict(
                method=method,
                bin=i,
                n=indices.sum(),
                forecast=p[indices].mean(),
                observed=y[indices].mean(),
                brier=((p[indices] - y[indices]) ** 2).mean(),
            )
