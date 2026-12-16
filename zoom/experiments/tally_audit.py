"""Independent check of both partitions and gradients. No model or references required."""

import argparse
from functools import cache

import numpy as np

from src.census_positions import positions
from src.vertex_study import verify

from .common import write


@cache
def paths(n):
    if n == 0:
        return ((),)

    def shift(seq, t):
        return tuple((i + t, j + t) for i, j in seq)

    skip = tuple(shift(other, 1) for other in paths(n - 1))
    take = tuple(((0, j - 1), *shift(other, j)) for j in range(1, n + 1) for other in paths(n - j))
    return skip + take


@cache
def features(n):
    seqs = paths(n)
    out = np.zeros((len(seqs), n, 2))
    cnt = np.array(list(map(len, seqs)))
    for k, s in enumerate(seqs):
        for i, j in s:
            out[k, i, 0] = out[k, j, 1] = 1
    return out, cnt


def law(z):
    hi = z.max()
    w = np.exp(z - hi)
    return np.log(w.sum()) + hi, w / w.sum()


def expected(x, h, t):
    """Gradient from enumeration of every pair of disjoint endpoints, without a scan."""
    a, cnt = features(len(x))
    c = min(int(t[:, 0].sum()), 3)
    cls = np.minimum(cnt, 3)
    score = np.sum(a * x[None, :, :], axis=(1, 2))
    z = np.full(4, -np.inf)
    for k in range(min(len(x), 3) + 1):
        z[k] = law(score[cls == k])[0]
    joint, p = law(score)
    inside = cls == c
    subset, r = law(score[inside])
    count, w = law(h[: min(len(h), len(x) + 1)])
    wt = p / 2
    wt[inside] += r / 2
    div = np.sqrt(max(1, t[:, 0].sum()))
    dx = (np.einsum("s,sij->ij", wt, a) - t) / div
    dh = np.zeros(4)
    dh[: len(w)] = w
    dh[c] -= 1
    loss = np.array([joint, subset, count]) - [(t * x).sum(), (t * x).sum(), h[c]]
    return z, loss, loss[:2].mean() / div + loss[2], dx, dh


def run(x, h, t, lengths):
    import mlx.core as mx

    from src.tally_law import criterion, losses, partitions

    v = mx.array(np.arange(x.shape[1])[None, :] < lengths[:, None])
    labels = mx.array(t, mx.float32)
    count = mx.array(t[:, :, 0].sum(1).astype("i"))

    def obj(y, logit):
        terms = losses(y, logit, v, labels, count)
        return criterion(terms, count).sum(), terms

    xx, hh = mx.array(x, mx.float32), mx.array(h, mx.float32)
    (value, terms), (dx, dh) = mx.value_and_grad(obj, argnums=(0, 1))(xx, hh)
    out = [partitions(xx, v), terms, value, dx, dh]
    mx.eval(*out)
    return [np.asarray(a).astype(float) for a in out]


def small(seed, scale, n=8):
    rng = np.random.default_rng(seed)
    lengths = np.arange(1, n + 1)
    x = rng.normal(size=(n, n, 2)).astype("f") * scale
    h = rng.normal(size=(n, 4)).astype("f") * scale
    t = np.zeros_like(x)
    for i, k in enumerate(lengths):
        feat, cnt = features(k)
        wanted = min(k, seed % 5)
        index = rng.choice(np.flatnonzero(cnt == wanted))
        t[i, :k] = feat[index]
    z, u, a, dx, dh = run(x, h, t, lengths)
    target = 0
    err = np.zeros(6)
    for i, k in enumerate(lengths):
        cls, loss, v, g, d = expected(
            x[i, :k].astype(float), h[i].astype(float), t[i, :k].astype(float)
        )
        target += v
        use = np.isfinite(cls)
        if np.any(z[i, ~use] > -1e18):
            raise ArithmeticError("Illegal path became feasible")
        values = [
            abs(z[i, use] - cls[use]).max(),
            abs(u[i] - loss).max(),
            abs(dx[i, :k] - g).max(),
            abs(dh[i] - d).max(),
            abs(dx[i, k:]).max(initial=0),
            0.0,
        ]
        err = np.maximum(err, values)
    err[-1] = abs(a - target)
    if not np.all(np.isfinite(err)):
        raise ArithmeticError("Nonfinite result")
    return err


def long(n, level, seed):
    import mlx.core as mx

    from src.tally_law import partitions

    x = np.random.default_rng(seed).normal(scale=2, size=(n, 2)).astype("f") + level
    using = partitions(mx.array(x[None]), mx.ones((1, n), mx.bool_))
    ref = positions(x, 0.2).logz
    actual = np.asarray(using)[0]
    if not np.isfinite(actual).all():
        raise ArithmeticError("Infinite partition")
    return dict(
        n=n,
        shift=level,
        peak=float(ref.max()),
        abs_logz=float(abs(actual - ref).max()),
        scaled=float((abs(actual - ref) / (1 + abs(ref))).max()),
    )


def main():
    import mlx.core as mx

    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true")
    gpu = p.parse_args().gpu
    device = "gpu" if gpu else "cpu"
    mx.set_default_device(mx.gpu if gpu else mx.cpu)
    verify("TALLY-PLAN.sha256")
    output = []
    names = ["logz", "term", "field_grad", "head_grad", "padding_grad", "sum_loss"]
    for scale in (0.0, 0.01, 1.0, 10.0, 32.0):
        peak = np.max([small(i + 61700, scale) for i in range(10)], axis=0)
        if max(peak[0:2]) >= 2e-3 or max(peak[2:4]) >= 1e-3 or peak[4] != 0 or peak[5] >= 5e-3:
            raise ArithmeticError(f"Outside small-case tolerance {peak}")
        output.append(
            dict(
                device=device,
                scale=scale,
                cases=80,
                paths=10 * sum(len(paths(k)) for k in range(1, 9)),
                **dict(zip(names, peak, strict=True)),
            )
        )
    rows = [
        dict(device=device, **long(n, v, n + 8451))
        for n in (15, 127, 512, 1300, 2048)
        for v in (-8.0, 0.0, 8.0)
    ]
    if max(r["scaled"] for r in rows) >= 1e-5:
        raise ArithmeticError("Long scan outside tolerance")
    write("tally_" + device + "_short", output)
    write("tally_" + device + "_long", rows)
    print(device, max(r["field_grad"] for r in output), max(r["scaled"] for r in rows))


if __name__ == "__main__":
    main()
