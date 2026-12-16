"""Independent fixed-plan and clairvoyant depth bounds for exact corpus F1."""

from fractions import Fraction

import numpy as np

from .rungs import length
from .rungs_signals import SEED

COMPARISONS = (
    "full",
    "fixed",
    "jump",
    "error",
    "doubt",
    "mean",
    "myopic",
    "reserve",
    "half",
    "fill",
)


def rate(counts):
    v = np.asarray(counts)
    if v.ndim < 2 or v.shape[-1] < 3 or not (v[..., 1:3] > 0).all():
        raise ValueError("Check hits and denominators")
    return np.stack((2 * v[..., 0], v[..., 1] + v[..., 2]), axis=-1).astype(np.int64)


def fixed(counts, depth, work):
    """Best query-independent randomization. Work is in units of one compulsory read."""
    z = np.asarray(counts)
    d = np.asarray(depth)
    q = np.atleast_1d(work)
    if (
        z.shape != (len(q), len(d), 2)
        or not np.isin(d, [1, 2, 3]).all()
        or d.min() != 1
        or not (z[..., 1] > 0).all()
        or not ((q >= 1) & (q <= 3)).all()
    ):
        raise ValueError("Infeasible fixed envelope")
    scores = np.where(d[None, :] <= q[:, None], z[..., 0] / z[..., 1], -np.inf)
    best = scores.max(axis=1)
    left = scores.argmax(axis=1)
    right = left.copy()
    weight = np.zeros(len(q))
    for i, j in zip(*np.where(d[:, None] < d[None, :]), strict=True):
        u = (q - d[i]) / (d[j] - d[i])
        w = u.clip(0, 1)[:, None]
        total = z[:, i] * (1 - w) + z[:, j] * w
        f1 = total[:, 0] / total[:, 1]
        use = (u > 0) & (u < 1) & (f1 > best)
        best[use], left[use], right[use], weight[use] = f1[use], i, j, u[use]
    return best, left, right, weight


def oracle(counts, charge, extra):
    """Exact ratio via integer comparison. At most one upgrade is fractional."""
    c = list(map(int, length(charge)))
    if (
        counts.shape != (len(c), 3, 2)
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts[:, :, 1] <= 0)
        or not isinstance(extra, (int, np.integer))
        or extra < 0
    ):
        raise ValueError("Infeasible privileged envelope")
    z = counts.tolist()
    start = tuple(sum(row[0][j] for row in z) for j in range(2))
    r = Fraction(*start)
    steps = 0
    while True:
        moves = []
        steps += 1
        for row, work in zip(z, c, strict=True):
            scores = [h * r.denominator - p * r.numerator for h, p in row]
            links = ((0, 1), (1, 2)) if 2 * scores[1] >= scores[0] + scores[2] else ((0, 2),)
            for i, j in links:
                if scores[j] <= scores[i]:
                    continue
                cost = (j - i) * work
                dx, dy = [row[j][k] - row[i][k] for k in range(2)]
                moves.append((Fraction(scores[j] - scores[i], cost), cost, dx, dy))
        moves.sort(key=lambda t: -t[0])
        left = int(extra)
        hit, den = start
        split = 0
        for _, work, dx, dy in moves:
            if left == 0:
                break
            if left < work:
                hit, den = hit * work + dx * left, den * work + dy * left
                split = 1
                left = 0
                break
            hit += dx
            den += dy
            left -= work
        improved = Fraction(hit, den)
        if improved == r:
            return dict(
                num=r.numerator,
                den=r.denominator,
                exact=float(r),
                iterations=steps,
                split=split,
                used=int(extra) - left,
            )
        if improved < r:
            raise ArithmeticError("Nonmonotone exact objective")
        r = improved


def effects(groups, readers, depth, cost, times, choices, *, repetitions=10000, seed=SEED):
    """Keep actual groups and recompute the static frontier for each sampled work ratio."""
    methods = ["index", *(q for q in COMPARISONS if q != "fixed")]
    inv = np.unique(groups, return_inverse=True)[1]
    n = len(inv)
    m = int(inv.max()) + 1
    k = len(depth)
    if readers.shape != (n, k, 2):
        raise ValueError("Wrong set of static readers")
    rows = np.column_stack((cost, times, readers.reshape(n, -1), *[choices[t] for t in methods]))
    by_group = np.zeros((m, rows.shape[1]))
    np.add.at(by_group, inv, rows)

    def evaluate(x):
        ref = x[:, 2 : 2 + 2 * k].reshape(len(x), k, 2)
        frontier = fixed(ref, depth, x[:, 1] / x[:, 0])[0]
        y = x[:, 2 + 2 * k :].reshape(len(x), len(methods), 2)
        answers = y[:, :, 0] / y[:, :, 1]
        f = dict(zip(methods, answers.T, strict=True), fixed=frontier)
        return np.column_stack([f["index"] - f[k] for k in COMPARISONS])

    base = evaluate(by_group.sum(0, keepdims=True))[0]
    out = []
    rng = np.random.default_rng(seed)
    for i in range(0, repetitions, 256):
        count = min(256, repetitions - i)
        draw = rng.integers(m, size=(count, m)) + np.arange(count)[:, None] * m
        weights = np.bincount(draw.ravel(), minlength=count * m).reshape(count, m)
        out.append(evaluate(weights @ by_group))
    q = 0.025 / len(COMPARISONS)
    intervals = np.quantile(np.vstack(out), [0.025, 0.975, q, 1 - q], axis=0)
    return [
        dict(
            control=name,
            n=n,
            sources=m,
            repetitions=repetitions,
            family=len(COMPARISONS),
            effect=d,
            low95=a,
            high95=b,
            low=c,
            high=h,
        )
        for name, d, (a, b, c, h) in zip(COMPARISONS, base, intervals.T, strict=True)
    ]
