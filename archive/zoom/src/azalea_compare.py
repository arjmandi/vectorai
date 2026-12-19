"""Whole-book inference with per-draw reselection and distinct fixed-policy comparisons."""

import numpy as np

from .guten import WIDTHS, check

DRAWS = 10000
SEED = 72568341
SCALES = (*map(str, WIDTHS), "average")
EXTRA = "fixed_mean"


def weights(n, draws=DRAWS, seed=SEED):
    check(n >= 2 and draws >= 2000)
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), draws)])


def rivals(books, names, data):
    """Align before aggregating. A duplicate book record is an error."""
    index = {int(b): i for i, b in enumerate(books)}
    choices = {k: i for i, k in enumerate(names)}
    check(len(index) == len(books) and len(choices) == len(names))
    scores = np.full((len(index), len(choices), 3), -1, "i")
    for title, choice, y in data:
        i = index[int(title)]
        j = choices[choice]
        check(np.all(scores[i, j] == -1) and len(y) == 3)
        scores[i, j] = y
    check((scores >= 0).all() and (scores <= 30).all())
    return scores


def maxima(weight, a, block=16):
    check(a.ndim == 3 and a.shape[2] == 3 and a.shape[1] >= 1)
    check(a.shape[0] == weight.shape[1] and np.all(weight.sum(1) == a.shape[0]))
    result = np.full((len(weight), 5), -np.inf)
    for i in range(0, a.shape[1], block):
        part = a[:, i : i + block]
        samples = (weight @ part.reshape(len(part), -1)).reshape(len(weight), -1, 3)
        result[:, :3] = np.maximum(result[:, :3], samples.max(1))
        result[:, 4] = np.maximum(result[:, 4], samples.sum(2).max(1) / 3.0)
    result[:, 3] = result[:, :3].sum(1) / 3.0
    return result


def compare(weight, name, subject, est, other_names, other):
    check(est.shape == (len(other), 3) and len(other_names) == other.shape[1])
    own = maxima(weight, est[:, None, :])
    top = maxima(weight, other)
    total = other.sum(0)
    best = [other_names[i] for i in total.argmax(0)]
    best.extend(["varies", other_names[total.sum(1).argmax()]])
    check(np.allclose(top[0, :3], total.max(0)))
    delta = (own - top) * (100 / (30 * len(est)))
    q = np.quantile(delta[1:], np.asarray([0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4]), axis=0)
    rows = []
    for j, key in enumerate((*SCALES, EXTRA)):
        scale = 3 if j >= 3 else 1
        size = scale * 30 * len(est)
        rows.append(
            dict(
                subject=subject,
                against=name,
                methods=len(other_names),
                level=key,
                n=size,
                policy=best[j],
                mine=round(own[0, j] * scale),
                rival=round(top[0, j] * scale),
                delta=delta[0, j],
                lo=q[0, j],
                hi=q[1, j],
                sim_lo=q[2, j],
                sim_hi=q[3, j],
                positive=int((delta[1:, j] > 0).sum()),
                seed=SEED,
                draws=len(weight) - 1,
            )
        )
    return rows
