"""A short, paid tail of conditional context comparisons. No answer or input needed at read time."""

from dataclasses import dataclass

import numpy as np
from angular_wire import read
from cavity_wire import predict
from contrast_plan import plan
from contrast_planes import compare
from string_wire import KEYS
from surface_map import conditional
from surface_public import embeddings


@dataclass
class Frame:
    pkt: dict
    order: np.ndarray
    labels: np.ndarray
    features: np.ndarray
    posterior: np.ndarray
    site: np.ndarray
    candidates: np.ndarray
    prob: np.ndarray


def prepare(base, assets, guide, depth, width):
    m, _, p, _, _, _, public = assets[:7]
    pkt = read(base, p)
    q, _ = predict(KEYS[guide], pkt, p, public)
    g = p["groups"][pkt["g"]]
    if np.min((g > 0).sum(1)) < 2**depth:
        raise ValueError("Too few alternatives")
    # Keep zero-probability invalid slots after real options in exact ties.
    q = np.where(g > 0, np.maximum(q.astype("f8"), 1.0e-30), 0)
    indices, nb, val = plan(q, width, depth)
    labels = np.take_along_axis(g, indices, axis=1)
    if labels.min() < 4:
        raise ValueError("Invalid public choice")
    v = embeddings(m)
    features = conditional(m, v[labels[:, 0]], v[labels])
    return Frame(pkt, nb, labels, features, q, np.flatnonzero(nb), indices, val)


def evaluate(frame, *, h=None, payload=None):
    if (h is None) == (payload is None):
        raise ValueError("Expected observations or a target")
    count = int(frame.order.sum())
    if payload is not None and (len(payload) != count or not np.isin(payload, [0, 1]).all()):
        raise ValueError("Corrupt observations")
    bits = []
    axes = []
    out = frame.labels[:, 0].copy()
    for i in frame.site:
        n = int(frame.order[i])
        if h is None:
            code, idx, rows = compare(
                frame.features[i, : 1 << n], answers=payload[len(bits) : len(bits) + n]
            )
        else:
            code, idx, rows = compare(frame.features[i, : 1 << n], state=h[i])
        out[i] = frame.labels[i, idx]
        bits.extend(code)
        axes.extend((i, *row) for row in rows)
    if len(bits) != count:
        raise ValueError("Wrong number of comparisons")
    return out, np.asarray(bits, "u1"), axes
