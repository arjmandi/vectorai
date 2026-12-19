"""Public state observations used by the selector and the independent reader."""

import numpy as np
from interpreter import FIELDS, Fact

WIDTHS = tuple(map(len, FIELDS))
SPLITS = np.cumsum(WIDTHS)[:-1]


def infer(z, w):
    logits = z @ w[:-1] + w[-1]
    chunks = np.split(logits, SPLITS, axis=1)
    ids = np.stack([x.argmax(axis=1) for x in chunks], axis=1)
    margins = []
    for x in chunks:
        pair = np.partition(x, -2, axis=1)[:, -2:]
        margins.append(pair[:, 1] - pair[:, 0])
    ids[ids[:, 0] > 1, 2] = -1
    ids[ids[:, 0] < 2, 3] = -1
    ids[ids[:, 0] != 4, 4] = -1
    confidence = np.where(ids >= 0, np.stack(margins, axis=1), np.inf).min(axis=1)
    return ids, confidence


def typed(ids):
    return [
        Fact(*(field[i] if i >= 0 else "" for i, field in zip(row, FIELDS, strict=True)))
        for row in ids
    ]


def histogram(ids):
    return np.concatenate(
        [
            np.bincount(col + 1, minlength=k + 1) / len(ids)
            for col, k in zip(ids.T, WIDTHS, strict=True)
        ]
    )


def means(z, width):
    starts = np.arange(0, len(z), width)
    lengths = np.minimum(width, len(z) - starts)
    return np.add.reduceat(z, starts, axis=0) / lengths[:, None]


def features(h, cap, readout):
    """Fixed summaries only. Does not read a question, label or candidate model."""
    z = np.asarray(h, float)
    n = len(z)
    if n < 1 or z.shape != (n, 24) or cap < 34 or not np.isfinite(z).all():
        raise ValueError("Invalid input to the writer")
    eps = 1e-12
    cov = np.cov(z.T, bias=True) if n > 1 else np.zeros((24, 24))
    power = np.maximum(0, np.linalg.eigvalsh(cov)[::-1])
    per = power / (power.sum() + eps)
    energy = np.sum(z * z, axis=1)
    ids, confidence = infer(z, readout)
    out = [
        np.log(n),
        8 * (cap - 32) / n,
        energy.mean(),
        energy.std(),
        power.sum(),
        1 / (np.sum(per**2) + eps) if power.sum() > eps else 0,
        *np.cumsum(per)[[0, 1, 3, 7, 11, 15]],
        *histogram(ids),
        confidence.mean(),
        confidence.std(),
        *np.quantile(confidence, [0.1, 0.5, 0.9]),
    ]
    for k in (1, 2, 4, 8, 16, 32, 64):
        if k >= n:
            out.extend((0.0,) * 4)
            continue
        a, b = ids[k:], ids[:-k]
        out.extend(
            (
                (z[k:] * z[:-k]).sum() / ((n - k) * energy.mean() + eps),
                (a == b).all(axis=1).mean(),
                (a[:, 0] == b[:, 0]).mean(),
                (a[:, 1] == b[:, 1]).mean(),
            )
        )
    for k in (4, 16, 64):
        avg = means(z, k)
        out.append(np.sum(avg * avg) / (len(avg) * energy.mean() + eps))
    return np.array(out, float)
