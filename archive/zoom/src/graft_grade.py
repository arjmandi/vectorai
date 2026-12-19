"""Reoptimize the static envelope when either the score counts or the work change."""

import numpy as np

from .rungs_grade import oracle

CONTROLS = (
    "count12",
    "small",
    "fused",
    "fixed",
    "gain",
    "signed",
    "change",
    "errors",
    "variance",
    "gap",
    "digest",
    "depth",
)


def fixed(counts, cost, budget):
    """Mixtures optimize expected hits divided by expected denominators."""
    a = np.asarray(counts, float)
    c = np.asarray(cost, float)
    b = np.asarray(budget, float)
    if (
        a.ndim != 3
        or a.shape[-1] != 2
        or c.shape != a.shape[:-1]
        or b.shape != (len(c),)
        or not np.isfinite(a).all()
        or not np.isfinite(c).all()
        or not np.isfinite(b).all()
        or not (c > 0).all()
        or not (a[..., 1] > 0).all()
        or (c.min(1) > b).any()
    ):
        raise ValueError("Invalid fixed comparator")
    row = np.arange(len(b))
    scores = np.where(c <= b[:, None], a[:, :, 0] / a[:, :, 1], -np.inf)
    first = scores.argmax(1)
    other = first.copy()
    top = scores[row, first]
    mix = np.zeros(len(b))
    for i in np.flatnonzero((c < b[:, None]).any(0)):
        for j in np.flatnonzero((c > b[:, None]).any(0)):
            take = (c[:, i] < b) & (c[:, j] > b)
            if not take.any():
                continue
            w = np.divide(b - c[:, i], c[:, j] - c[:, i], out=np.zeros(len(b)), where=take)
            pair = a[:, i] + w[:, None] * (a[:, j] - a[:, i])
            test = pair[:, 0] / pair[:, 1]
            use = take & (test > top)
            top[use] = test[use]
            first[use], other[use], mix[use] = i, j, w[use]
    return top, first, other, mix


def ceiling(start, second, charge, cap):
    # Duplicate the second option at twice its cost. It is always weakly dominated.
    return oracle(np.stack((start, second, second), 1), charge, int(cap))


def intervals(groups, counts, cost, paid, readers, reps=10000, seed=603195):
    """Bootstrap on passages, conditional on the frozen allocation."""
    n, k = cost.shape
    inv = np.unique(groups, return_inverse=True)[1]
    if len(inv) != n or counts.shape != (n, k, 2) or paid.shape != (n,) or not n or reps < 1:
        raise ValueError("Check evaluation inputs")
    m = int(inv.max()) + 1
    names = ["discount", *(t for t in CONTROLS if t != "fixed")]
    rows = np.column_stack([paid, cost, counts.reshape(n, -1), *(readers[t] for t in names)])
    blocks = np.zeros((m, rows.shape[1]))
    np.add.at(blocks, inv, rows)

    def evaluate(x):
        ref = x[:, 1 + k : 1 + 3 * k].reshape(len(x), k, 2)
        out = fixed(ref, x[:, 1 : 1 + k], x[:, 0])[0]
        v = x[:, 1 + 3 * k :].reshape(len(x), len(names), 2)
        z = dict(zip(names, (v[:, :, 0] / v[:, :, 1]).T, strict=True), fixed=out)
        return np.column_stack([z["discount"] - z[t] for t in CONTROLS])

    original = evaluate(blocks.sum(0, keepdims=True))[0]
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0, reps, 256):
        block = min(reps - i, 256)
        draw = rng.integers(m, size=(block, m)) + m * np.arange(block)[:, None]
        w = np.bincount(draw.ravel(), minlength=block * m).reshape(block, m)
        samples.append(evaluate(w @ blocks))
    q = 0.025 / len(CONTROLS)
    ci = np.quantile(np.vstack(samples), [0.025, 0.975, q, 1 - q], axis=0)
    return [
        dict(
            comparison=t,
            n=n,
            groups=m,
            resamples=reps,
            family=len(CONTROLS),
            effect=v,
            lo=low,
            hi=high,
            sim_lo=sl,
            sim_hi=sh,
        )
        for t, v, (low, high, sl, sh) in zip(CONTROLS, original, ci.T, strict=True)
    ]
