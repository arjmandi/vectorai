"""Float64 scalar check, including the null logit derivative. No device operations."""

import numpy as np

from .guten import check


def oracle(z, local, pool, count):
    b, g, n, h = z.shape
    losses = np.zeros((3, b))
    grads = np.zeros((3, *z.shape))

    def marginal(k, c, start, end, weights, y, scale):
        vals = np.asarray(z[c][start, end, d], dtype="d") - np.asarray(z[c][start, 0, d], dtype="d")
        target = y.astype("d") * weights
        if target.sum() > 0:
            target /= target.sum()
        peak = max(0.0, max(vals))
        raw = np.exp(vals - peak) * weights
        total = np.exp(-peak) + raw.sum()
        result = peak + np.log(total) - target @ vals
        losses[k, c] += scale * result
        delta = scale * (raw / total - target)
        np.add.at(grads[k, c, :, :, d], (start, end), delta)
        np.add.at(grads[k, c, :, 0, d], start, -delta)

    for c in range(b):
        for d in range(h):
            ok = count[c, :, :, d] > 0
            per = np.where(ok.any(1), np.where(local[c, :, :, d].any(1), 1.0, 0.25), 0.0)
            check(per.sum() > 0)
            for i, s in enumerate(per / per.sum()):
                if s:
                    ids = np.flatnonzero(ok[i])
                    marginal(
                        0,
                        c,
                        np.full(len(ids), i),
                        ids,
                        np.ones(len(ids)),
                        local[c, i, ids, d],
                        s / h,
                    )
            a, t = np.nonzero(ok)
            y = pool[c, a, t, d]
            marginal(1, c, a, t, np.ones(len(a)), y, 1 / h)
            marginal(2, c, a, t, 1 / count[c, a, t, d].astype("d"), y, 1 / h)
    for arr in (losses, grads):
        arr[1:] = 0.5 * (arr[1:] + arr[0])
    return losses, grads / b
