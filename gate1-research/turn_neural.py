"""Two-stage conditional residual quantizer. NumPy reader and independent beam encoding."""

import numpy as np

BLOCKS = 2
WIDTH = 48
HIDDEN = 96


def reconstruction(params, first, second):
    a = params["first"][first]
    b = params["second"][second]
    embed = b @ params["embed.weight"].T
    v = (
        embed
        + np.concatenate([embed, a], axis=-1) @ params["joint.weight"].T
        + params["joint.bias"]
    )
    for i in range(BLOCKS):
        h = v @ params[f"up.{i}.weight"].T
        v = v + np.maximum(0.0, h) @ params[f"down.{i}.weight"].T
    return (a + b + v @ params["out.weight"].T) * float(params["scale"])


def select(x, centers, k):
    s = np.einsum("nd,nd->n", centers, centers) - 2 * (x @ centers.T)
    return np.argsort(s, kind="stable", axis=-1)[..., :k]


def beam(x, params, width=8, preselect=12, neural=True):
    """The additive control can consider all second-stage codewords."""
    scale = float(params["scale"]) if neural else 1.0
    first, second = params["first"], params["second"]
    if not neural:
        # Exact minimization over both stages using an additive cross term.
        score = (first * first).sum(1) - 2 * x @ first.T
        base = (second * second).sum(1) - 2 * x @ second.T
        cross = 2 * first @ second.T
        pairs = []
        for i in range(0, len(x), 64):
            d = score[i : i + 64, :, None] + base[i : i + 64, None, :] + cross
            pairs.append(np.argmin(d.reshape(len(d), -1), axis=1))
        return np.divmod(np.concatenate(pairs), len(second))
    out = []
    for i in range(0, len(x), 32):
        target = x[i : i + 32]
        coarse = select(target / scale, first, width)
        residual = target[:, None, :] / scale - first[coarse]
        fine = select(residual, second, preselect)
        n = len(target)
        a = np.broadcast_to(coarse[..., None], fine.shape).reshape(n, -1)
        b = fine.reshape(n, -1)
        candidate = reconstruction(params, a.ravel(), b.ravel()).reshape(n, -1, x.shape[1])
        idx = np.argmin(((candidate - target[:, None, :]) ** 2).sum(2), axis=1)
        out.append(np.stack((a[np.arange(n), idx], b[np.arange(n), idx]), axis=-1))
    return np.concatenate(out).T
