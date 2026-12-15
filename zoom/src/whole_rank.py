"""Independent paragraph forecasts. The optional second stage uses only local MaxSim values."""

import numpy as np

from .index import BM
from .price_path import quantize

BASE_WIDTH = 2 + 2 + 4 * 5


def cheap_signals(questions, docs, cosines, plain, bm=None):
    """Build the observable features over every paragraph, before late interaction."""
    m = np.asarray(cosines, dtype="f")
    q = np.asarray(plain, dtype="f")
    b = (BM(docs) if bm is None else bm).score(questions)
    if m.shape != b.shape or q.shape != b.shape or min(m.shape) <= 0:
        raise ValueError("Check question and document axes")
    size = np.array([len(row.split()) for row in docs], "i")
    if min(size) < 1:
        raise ValueError("Empty paragraph")
    n = np.asarray([len(row.split()) for row in questions], "f")[:, None]
    conj = np.asarray([row.casefold().count(" and ") for row in questions], "f")[:, None]
    z = np.empty((*m.shape, BASE_WIDTH), "f")
    z[:, :, 0] = size
    z[:, :, 1] = size / size.mean()
    z[:, :, 2] = n
    z[:, :, 3] = conj

    def add(x, pos):
        peak = x.max(axis=1, keepdims=True)
        s = (x - x.mean(axis=1, keepdims=True)) / np.maximum(1e-6, x.std(axis=1, keepdims=True))
        z[:, :, pos] = x
        z[:, :, pos + 1] = s
        z[:, :, pos + 2] = x - peak
        z[:, :, pos + 3] = s.max(axis=1, keepdims=True)
        z[:, :, pos + 4] = peak
        return s

    t = add(b, 4) + add(m, 9) + add(q, 14)
    add(t, 19)
    return z


def local_maxsim(v):
    """Each expensive descriptor is isolated from other paragraphs and requests."""
    v = np.asarray(v, dtype="f")
    if v.ndim < 2 or v.shape[-1] != 32 or not np.isfinite(v).all():
        raise ValueError("Expected 32 valid responses per passage")
    y = np.sort(v, axis=-1)
    return np.concatenate(
        [
            y[..., [0, 2, 5, 9, 15, 20, 24, 28, 30, 31]],
            np.stack(
                [
                    y.mean(-1),
                    y.std(-1),
                    y[..., :8].mean(-1),
                    y[..., -8:].mean(-1),
                    v[..., 2:8].mean(-1),
                    v[..., 8:16].mean(-1),
                    v[..., 16:].mean(-1),
                    v[..., 0],
                    v[..., 1],
                    (v > 0.8).sum(-1),
                ],
                -1,
            ).astype("f"),
        ],
        axis=-1,
    )


def block(design, token, arm):
    if arm not in ("base", "plain", "full", "no_size", "late"):
        raise ValueError("Unknown estimator")
    z = design[..., 2:] if arm in ("plain", "no_size") else design
    if arm in ("full", "no_size", "late"):
        maxsim = local_maxsim(token)
        return maxsim if arm == "late" else np.concatenate([z, maxsim], axis=-1)
    return z


def calc(model, design):
    shape = design.shape[:-1]
    result = model.predict(
        design.reshape(-1, design.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
    )
    return np.asarray(result, dtype="f").reshape(shape)


def intercept(logit):
    return quantize(-np.logaddexp(0.0, -np.asarray(logit, dtype="d")))


def box(base, cap):
    base = np.asarray(base, dtype="d")
    if not np.isfinite(cap) or cap < 0 or not np.isfinite(base).all():
        raise ValueError("Invalid correction radius")
    return intercept(base - cap), intercept(base + cap)


def project(base, second, cap):
    lo, hi = box(base, cap)
    return np.clip(intercept(second), lo, hi)
