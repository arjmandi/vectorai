"""Independent arithmetic, ceilings and title-paired contrasts for the role study."""

import numpy as np

from .role_math import degree, integrate, signature
from .shelves_grade import resamples
from .vertex_score import group


def ceiling(bits, lengths, needed, caps):
    """Minimum charge of each attainable support subset, allowing repeated locations."""
    if (
        bits.shape != lengths.shape
        or bits.ndim != 2
        or needed.shape != (len(bits),)
        or bits.dtype.kind not in "ui"
        or np.any((bits < 0) | (bits > 15))
        or np.any((needed < 1) | (needed > 4))
        or np.any(bits >= (1 << needed.astype(int))[:, None])
        or np.any(lengths <= 0)
        or lengths.dtype.kind not in "iu"
        or not len(caps)
        or min(caps) < 0
        or max(caps) > 10**8
    ):
        raise ValueError("Check source charges")
    best = np.full((len(bits), 16), int(max(caps)) + 1, dtype="i8")
    best[:, 0] = 0
    idx = np.arange(16)
    for i, j in zip(*np.nonzero(bits), strict=True):
        # Multiple old subsets can yield the same union. Keep the cheapest.
        np.minimum.at(best[i], idx | int(bits[i, j]), best[i] + int(lengths[i, j]))
    values = np.bitwise_count(idx)
    return np.stack([np.max((best <= cap) * values, axis=1) for cap in caps], axis=1)


def fractional(value, words, cap):
    """Relax to fractions. The linear value of every selected item is an upper charge."""
    if (
        value.shape != words.shape
        or words.ndim != 2
        or words.dtype.kind not in "iu"
        or not np.isfinite(value).all()
        or not np.all(value >= 0)
        or not np.all(words >= 1)
        or not 0 <= cap <= 10**8
    ):
        raise ValueError("Invalid upper bound")
    priority = np.argsort(-value / words, axis=1, kind="stable")
    cost = np.take_along_axis(words, priority, axis=1).astype("i8")
    used = np.cumsum(cost, axis=1) - cost
    mass = np.minimum(1, np.maximum(0, cap - used) / cost)
    return np.sum(mass * np.take_along_axis(value, priority, axis=1), axis=1)


def measures(title, mask, scores):
    if title.ndim != 1 or title.shape != mask.shape or mask.dtype != bool or not mask.any():
        raise ValueError("Check sampling unit")
    work = group(title)
    matrix = np.stack(list(scores.values()), axis=1)
    if matrix.ndim != 2 or len(matrix) != len(title) or not np.isfinite(matrix).all():
        raise ValueError("Wrong scores")
    panel = []
    for b in np.unique(work[mask]):
        use = mask & (work == b)
        means = dict(zip(scores, matrix[use].mean(0), strict=True))
        panel.append(dict(work=int(b), n=int(use.sum()), **means))
    summary = dict(
        works=len(panel),
        n=int(mask.sum()),
        **{k: np.mean([r[k] for r in panel]) for k in scores},
        **{"pool_" + k: v for k, v in zip(scores, matrix[mask].mean(0), strict=True)},
    )
    return summary, panel


def uncertainty(effects, family, draws=20_000, seed=916301):
    """Paired percentile intervals on equal-work means, with simultaneous tails."""
    d = np.asarray(effects, dtype=float)
    if (
        d.ndim != 2
        or d.shape[1] < 2
        or d.shape[0] != family
        or family < 1
        or draws < 1000
        or not np.isfinite(d).all()
    ):
        raise ValueError("Invalid contrasts")
    rng = np.random.default_rng(seed)
    w = resamples(rng, "title", [1] * d.shape[1], draws)
    reps = w @ d.T
    result = []
    a = 0.025 / family
    for series, observed in zip(reps.T, d, strict=True):
        low, high, lower, upper = np.quantile(series, [0.025, 0.975, a, 1 - a])
        result.append(
            dict(
                family=family,
                draws=draws,
                seed=seed,
                n_works=len(observed),
                effect=observed.mean(),
                low=low,
                high=high,
                lower=lower,
                upper=upper,
                positive=int(np.sum(observed > 1e-12)),
                negative=int(np.sum(observed < -1e-12)),
            )
        )
    return result


def compare(keys, tab):
    diffs = []
    points = []
    expected = None
    for a, b, value in keys:
        left, right = tab[a], tab[b]
        ix = [r["work"] for r in left]
        if len(set(ix)) != len(ix) or ix != sorted(ix) or ix != [r["work"] for r in right]:
            raise ValueError("Unpaired work")
        if expected is not None and expected != ix:
            raise ValueError("Resamples require common units")
        expected = ix
        if [r["n"] for r in left] != [r["n"] for r in right]:
            raise ValueError("Unequal eligibility")
        x, y = [np.array([r[value] for r in t]) for t in (left, right)]
        diffs.append(x - y)
        points.append(
            dict(
                left=a,
                right=b,
                metric=value,
                n=sum(r["n"] for r in left),
                x=x.mean(),
                y=y.mean(),
            )
        )
    return [
        dict(**t, **interval)
        for t, interval in zip(points, uncertainty(diffs, len(keys)), strict=True)
    ]


def agreement(p, keys):
    """Integrate the log-field, then compare with the positive serving recurrence."""
    _, _, z = p.solver.population(p.w, keys)
    series = np.array([integrate(signature(v)) for v in p.w])
    positive = z > 0
    if not positive.all() or not np.isfinite(series).all():
        raise ValueError("Failed positive control")
    relative = np.abs(series / z - 1)
    total = np.array([degree(t) for t in series])
    relsum = np.abs(total / p.z - 1)
    return dict(
        n=len(keys),
        entries=z.size,
        negative=int(np.sum(series < 0)),
        absmax=np.max(np.abs(series - z)),
        p99=np.quantile(relative, 0.99),
        relmax=relative.max(),
        totalmax=relsum.max(),
        over=int(np.sum(relative > 1e-8)),
    )
