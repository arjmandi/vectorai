"""Plan nested literal quotations of one, three and five sentences."""

import numpy as np
from scipy.special import expit


def starts(centers, n, level):
    return np.minimum(n[:, None] - 2 * level - 1, np.maximum(0, centers - level))


def nested(centers, n, values, greedy=False):
    """Best path within a retrieved finite set of centers, allowing the center to shift."""
    centers = np.asarray(centers)
    n = np.asarray(n)
    v = np.asarray(values, dtype="d")
    if (
        centers.ndim != 2
        or len(centers) != len(n)
        or v.shape != (len(centers), 3, centers.shape[1])
        or not np.isfinite(v).all()
        or (n < 5).any()
        or (centers < 0).any()
        or (centers >= n[:, None]).any()
    ):
        raise ValueError("Invalid source or score dimensions")
    out = []
    history = np.arange(len(n))
    if not greedy:
        v = v.copy()
        for level in [1, 0]:
            old = starts(centers, n, level)
            new = starts(centers, n, level + 1)
            use = old[:, :, None] - new[:, None, :]
            v[:, level] += np.where((0 <= use) & (use <= 2), v[:, level + 1, None, :], -np.inf).max(
                2
            )
    mask = True
    for level in range(3):
        choice = np.argmax(np.where(mask, v[:, level], -np.inf), axis=1)
        out.append(choice)
        if level < 2:
            delta = starts(centers, n, level)[history, choice, None] - starts(centers, n, level + 1)
            mask = (0 <= delta) & (delta <= 2)
    return np.stack(out, axis=1)


def scores(raw, mix, weight, temperature):
    if (
        not 0 <= mix <= 1
        or len(weight) != 3
        or temperature <= 0
        or not np.isfinite([*weight, temperature]).all()
    ):
        raise ValueError("Invalid policy")
    u = np.stack([raw["center"], raw["middle"], raw["cover"]], axis=1)
    p = expit(u / temperature)
    v = (1.0 - mix) * p + mix * p.mean(1, keepdims=True)
    return v * np.asarray(weight)[None, :, None]


def resolve(ids, n, u, method):
    if method in {"joint", "greedy"}:
        idx = nested(ids, n, u, method == "greedy")
    elif method == "free":
        idx = u.argmax(2)
    elif method == "centered":
        idx = np.repeat(u.sum(1).argmax(1)[:, None], 3, axis=1)
    else:
        raise ValueError("Unknown path method")
    return np.take_along_axis(ids, idx, axis=1)
