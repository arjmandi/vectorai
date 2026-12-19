"""Application losses computed only from the source embedding and candidate readouts."""

from dataclasses import dataclass

import numpy as np

from .attributes import histogram, infer, means
from .equation import STEPS
from .packet import BLOCK, MODES, TILE, WIDTH, groups
from .profiles import METRICS
from .words import predict


@dataclass
class Source:
    state: np.ndarray
    fields: np.ndarray
    slots: np.ndarray
    links: np.ndarray
    changes: np.ndarray
    recent: np.ndarray
    aggregates: np.ndarray
    scales: tuple


def indices(a):
    links, changes, recent = [], [], []
    for column in (1, 3):
        for value in np.unique(a[:, column]):
            if value < 0:
                continue
            sites = np.flatnonzero(a[:, column] == value)
            recent.append(sites[-1])
            before = np.searchsorted(sites, sites - 16, side="right") - 1
            keep = before >= 0
            links.extend(zip(sites[before[keep]], sites[keep], strict=True))
            change = (a[sites[1:]] != a[sites[:-1]]).any(axis=1)
            changes.extend(zip(sites[:-1][change], sites[1:][change], strict=True))
    return (
        np.asarray(links, int).reshape(-1, 2),
        np.asarray(changes, int).reshape(-1, 2),
        np.array(recent, int),
    )


def source(z, reader, word):
    fields, _ = infer(z, reader)
    return Source(
        z,
        fields,
        predict(z, word),
        *indices(fields),
        histogram(fields),
        tuple(means(z, k) for k in (4, 16, 64)),
    )


def normalized(y, z):
    err = np.sum((y - z) ** 2)
    denom = err + np.sum(y * y)
    return err / denom if denom else 0.0


def polarity(observed, restored):
    y = observed[:, 0] == 1
    z = restored[:, 0] == 1
    return np.mean([(z[mask] != y[mask]).mean() for mask in (y, ~y) if mask.any()])


def wording(y, z):
    return (y != z).sum() / max(1, ((y != 0) | (z != 0)).sum())


def work(n, candidate):
    if candidate.family == "tree":
        return 0.0
    length = groups(n) * BLOCK
    links = length if candidate.flags & 2 else TILE
    base = groups(n) * MODES * BLOCK * WIDTH
    stages = 4 * STEPS if candidate.family == "ode" else 2
    projections = length * 6 * WIDTH**2
    return (base + stages * (projections + 2 * length * links * WIDTH)) / (
        base + 4 * STEPS * (projections + 2 * length**2 * WIDTH)
    )


def costs(src, read, candidate, cap, size):
    wrong = (src.fields != read["fields"]).any(axis=1)
    early_wrong = (src.fields != read["early"]).any(axis=1)
    first_wrong = (src.fields != read["prefix"]).any(axis=1)
    changed = (read["prefix"] != read["fields"]).any(axis=1)
    confident = np.argsort(-read["confidence"], kind="stable")[: (len(wrong) + 1) // 2]

    def broken(pairs):
        return wrong[pairs].any(axis=1).mean() if len(pairs) else 0.0

    z = read["z"]
    result = dict(
        state=normalized(src.state, z),
        facts=wrong.mean(),
        polarity=polarity(src.fields, read["fields"]),
        wording=wording(src.slots, read["slots"]),
        scales=np.mean(
            [normalized(y, means(z, k)) for y, k in zip(src.scales, (4, 16, 64), strict=True)]
        ),
        links=broken(src.links),
        changes=broken(src.changes),
        recent=wrong[src.recent].mean() if len(src.recent) else 0.0,
        aggregate=np.abs(src.aggregates - histogram(read["fields"])).sum()
        / (2 * src.fields.shape[1]),
        early=early_wrong.mean(),
        unsafe=early_wrong[confident].mean(),
        prefix=first_wrong.mean(),
        revision=changed.mean(),
        work=work(len(wrong), candidate),
        rate=size / cap,
    )
    vector = np.array([result[k] for k in METRICS])
    if not np.all((0 <= vector) & (vector <= 1 + 1e-12)):
        raise ArithmeticError("Loss outside [0,1]")
    return np.minimum(1, vector)
