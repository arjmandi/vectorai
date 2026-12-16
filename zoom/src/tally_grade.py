"""Scoring code kept separate from the count forecaster and address decisions."""

from collections import Counter

import numpy as np

from .enumeration_metrics import transitions
from .tally_choice import LEVELS

CONTRASTS = (
    ("expanded", "ablate12"),
    ("expanded", "ordinary12"),
    ("expanded", "head12"),
    ("expanded", "ordinary_free"),
    ("expanded", "path_free"),
    ("expanded", "mini"),
    ("expanded", "paper"),
    ("multi", "ordinary12"),
    ("multi", "mini"),
    ("multi", "paper"),
)


def expansion(surfaces, gold, earlier, later):
    result = Counter()
    for x, g, a, b in zip(surfaces, gold, earlier, later, strict=True):
        delta = transitions(x, a, b)
        result.update(delta)
        u, v = set(x.names(a)), set(x.names(b))
        result.update(
            requests=1,
            new_hits=len((v - u) & g),
            new_wrong=len(v - u - g),
            lost_hits=len((u - v) & g),
            fixed=int(g != u and g == v),
            lost=int(g == u and g != v),
        )
    return dict(result)


def log_probs(z):
    h = np.asarray(z, float)
    if (
        h.ndim != 2
        or h.shape[1] != 4
        or np.any(~np.isfinite(h[:, 0]))
        or np.isnan(h).any()
        or np.isposinf(h).any()
    ):
        raise ValueError("Check count logits")
    centered = h - h.max(axis=1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(1, keepdims=True))


def count_metrics(logp, labels):
    if logp.shape != (len(labels), 4) or np.any((labels < 0) | (labels > 3)):
        raise ValueError("Four classes required")
    probabilities = np.exp(logp)
    if not np.allclose(probabilities.sum(1), 1.0, rtol=0.0, atol=1.0e-10):
        raise ValueError("Check normalization")
    loss = -logp[np.arange(len(labels)), labels]
    if not np.isfinite(loss).all():
        raise ArithmeticError("Infeasible true count")
    return dict(
        n=len(labels),
        nll=float(loss.mean()),
        correct=int((logp.argmax(1) == labels).sum()),
        accuracy=float((logp.argmax(1) == labels).mean()),
        brier=float(np.square(probabilities - np.eye(4)[labels]).sum(1).mean()),
        true_null=float((labels == 0).mean()),
        pred_null=float(probabilities[:, 0].mean()),
        null_brier=float(np.square(probabilities[:, 0] - (labels == 0)).mean()),
        null_accuracy=float(((probabilities[:, 0] > 0.5) == (labels == 0)).mean()),
    )


def forecasts(dec, z, h):
    valid = np.isfinite(z)
    g = dec.trust
    raw = np.where(valid, h, -np.inf)
    safe_z = np.where(valid, z, 0.0)
    offset = np.zeros(4)
    offset[0] = np.log(dec.null)
    mixed = (1 - g) * safe_z + g * h / dec.head + offset
    return {
        "field": log_probs(z),
        "head": log_probs(raw),
        "mixture": log_probs(np.where(valid, mixed, -np.inf)),
        "ablate": log_probs(z + offset),
    }


def levels(method, source):
    out = {k: source[method + "_" + k] for k in LEVELS}
    if len(set(map(len, out.values()))) != 1:
        raise ValueError("Mismatched display lengths")
    return out
