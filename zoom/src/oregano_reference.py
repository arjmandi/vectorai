"""Independent float64 checks, including explicit summation over all short substrings."""

import numpy as np

from .oregano import CAP, K


def potentials(z):
    v = z.astype(float)
    d = v[..., :4] - v[..., :1, :4]
    d[..., 2:] /= 2.0
    d = np.clip(d, [-12, -12, -6, -6], [4, 4, 2, 2])
    return d, np.clip(v[..., 0, 4:] - v[..., 0, 4:5], -5, 5)


def parts(d, mask):
    start, end = mask.T
    i = np.arange(len(d))
    width = i[:, None] - i[None, :]
    allowed = (width >= 0) & (width < CAP) & end[:, None] & start[None, :]
    first, last, later, early = np.exp(d).T
    incoming = allowed @ first
    mass = [1.0]
    for _ in range(K):
        mass.append(last @ incoming)
        before = np.r_[0.0, np.cumsum(early * incoming)[:-1]]
        incoming = allowed @ (before * later)
    return np.array(mass)


def scores(row, mask, target, num):
    d, b = potentials(row)
    class_loss = np.log(np.exp(b).sum()) - b[num]
    role = 0.0
    for j in range(4):
        role += np.log(1.0 + np.exp(d[mask[:, j % 2], j]).sum())
        if target[:, j].any():
            role -= d[target[:, j], j].mean()
    role /= 4.0
    total = parts(d, mask) @ np.exp(b)
    complete = np.log(total) - d[target].sum() - b[num]
    base = 0.5 * (role + class_loss)
    return np.array([base, 0.5 * base + 0.25 * complete, complete, role, class_loss])


def reference(z, mask, target, num, reweight=True):
    rows = []
    for group, visible, support, size in zip(z, mask, target, num, strict=True):
        total = []
        weights = []
        for x, m, y, k in zip(group, visible, support, size, strict=True):
            if m.any():
                total.append(scores(x, m, y, k))
                weights.append((4 if k > 1 else (1 if k else 0.25)) if reweight else 1.0)
        rows.append(np.average(total, axis=0, weights=weights))
    return np.stack(rows, axis=1)


def exhaustive(d, mask):
    out = np.zeros(K + 1)
    out[0] = 1.0

    def step(k, pos, prefix):
        for i in range(pos, len(d)):
            if not mask[i, 0]:
                continue
            for j in range(i, min(len(d), i + CAP)):
                if mask[j, 1]:
                    score = prefix + d[i, 2 if k else 0]
                    out[k + 1] += np.exp(score + d[j, 1])
                    if k + 1 < K:
                        step(k + 1, j + 1, score + d[j, 3])

    step(0, 0, 0.0)
    return out
