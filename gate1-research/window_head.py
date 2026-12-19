"""Cross-statement public readouts. No side inputs."""

import numpy as np

from machine import attributes


def project(y, frame):
    return (y - frame["center"]) @ frame["basis"]


def lift(z, frame):
    return z @ frame["basis"].T + frame["center"]


def infer(y, frame):
    full = y @ frame["weights"] + frame["intercept"]
    return split_logits(full, frame)


def split_logits(full, frame):
    n = sum(attributes.WIDTHS)
    attr = np.split(full[:, :n], attributes.SPLITS, axis=1)
    ids = np.column_stack([a.argmax(1) for a in attr])
    ids[ids[:, 0] > 1, 2] = -1
    ids[ids[:, 0] < 2, 3] = -1
    ids[ids[:, 0] != 4, 4] = -1
    word = full[:, n:]
    edges = frame["offsets"]
    pred = np.column_stack(
        [
            frame["values"][start:stop][word[:, start:stop].argmax(1)]
            for start, stop in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    return ids, pred
