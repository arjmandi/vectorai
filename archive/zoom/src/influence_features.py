"""Features shared by the four models that may influence unread addresses."""

import numpy as np

from .race_review import features
from .reading_budget import log_wait


def unary(s, words, ids, role):
    if (
        s.ndim != 2
        or words.shape != s.shape
        or ids.shape != s.shape
        or role.shape != s.shape + (4,)
        or not np.isfinite(s).all()
        or words.min() <= 0
        or ids.min() < 0
        or not np.isfinite(role).all()
        or s.shape[1] != 512
    ):
        raise ValueError("Check first-stage measurements")
    highest = s.max(1, keepdims=True)
    order = np.argsort(np.argsort(-s, axis=1, kind="stable"), axis=1)
    margin = np.broadcast_to(highest, s.shape)
    absolute = ids / (1.0 + ids.max(1, keepdims=True))
    m = role.max(2)
    return np.concatenate(
        [
            np.stack(
                [
                    s,
                    s - highest,
                    margin,
                    np.log1p(order),
                    np.log1p(np.broadcast_to(np.arange(512), s.shape)),
                    log_wait(words, 1024),
                    np.log(words),
                    absolute,
                    m,
                    role.mean(2),
                    role.min(2),
                    role.std(2),
                    (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), 0.25),
                ],
                axis=-1,
            ),
            role,
        ],
        axis=2,
    ).astype("f")


def reports(s, words, k, z):
    x = features(s, words, k, z)
    a = np.take_along_axis(s, k, 1)
    high = z.max(1)
    info = np.column_stack(
        [
            np.full(len(z), np.log(z.shape[1])),
            high,
            z.mean(1),
            z.std(1),
            np.partition(z, -2, axis=1)[:, -2],
            a.min(1),
            a.mean(1),
            a.std(1),
            (z >= 7.0).mean(1),
            (z <= 2.0).mean(1),
        ]
    )
    out = np.zeros((*s.shape, info.shape[1] + 1 + x.shape[-1]), "f")
    out[:, :, : info.shape[1]] = info[:, None, :]
    rows = np.arange(len(s))[:, None]
    out[rows, k, info.shape[1]] = 1
    out[rows, k, info.shape[1] + 1 :] = x
    return out


def draw(s, hit, seed):
    """Match exactly the same observations across all three communication laws."""
    if s.ndim != 2 or s.shape != hit.shape or s.shape[1] != 512 or hit.dtype != bool:
        raise ValueError("Invalid training panel")
    rng = np.random.default_rng(seed)
    forced = hit.copy()
    order = np.argsort(-s, axis=1, kind="stable")
    forced[np.arange(len(s))[:, None], order[:, :32]] = True
    keep = forced.copy()
    for i, row in enumerate(order):
        keep[i, rng.choice(row[32:], 48, replace=False)] = True
    a, b = np.nonzero(keep)
    weights = np.where(forced[a, b], 1.0, 10.0)
    return a, b, weights


def compose(prior, reports, graph, channel=None):
    if (
        prior.ndim != 2
        or graph.shape != (len(prior), 10)
        or reports.ndim != 2
        or len(reports) != len(prior)
    ):
        raise ValueError("Missing address features")
    columns = (prior, reports, graph)
    if channel is not None:
        if channel.shape != (len(prior), 20):
            raise ValueError("Check communication width")
        columns = (*columns, channel)
    data = np.concatenate(columns, axis=-1).astype("f", copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Invalid observation")
    return data
