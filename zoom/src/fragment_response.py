"""Independent and multiscale passage signals. A call sees one book and one query only."""

import numpy as np


def scale(x):
    return (x - x.mean(-1, keepdims=True)) / np.maximum(1e-5, x.std(-1, keepdims=True))


def contrast(x, background):
    """Residual after projecting each fragment response away from whole-question relevance."""
    a = scale(x)
    b = scale(background)
    den = np.maximum(1e-5, (b * b).sum(-1, keepdims=True))
    return scale(a - (a * b).sum(-1, keepdims=True) * b / den)


def detail(x, base, addresses):
    """Evidence from different parts of a question, including what the leading passage misses."""
    z = scale(x)
    r = contrast(x, base)
    out = []
    best = z.max(1, keepdims=True)
    for v in (x, z, r, z - best):
        large = v.max(0)
        out.extend([large, v.mean(0), v.min(0), v.std(0), large - v.mean(0)])
    for depth in (1, 4):
        winner = z[:, addresses[:depth]].max(1, keepdims=True)
        a = z - winner
        out.extend([a.max(0), np.maximum(0, a).sum(0), (a > 0).sum(0)])
    return np.column_stack([v[addresses] for v in out]).astype("f")


def response(x, ptr):
    """Mean and maximum of each segment bank, plus mean position relative to the strongest group."""
    counts = np.diff(ptr)
    first = ptr[:-1]
    avg = np.add.reduceat(x, first, axis=-1) / counts
    high = np.maximum.reduceat(x, first, axis=-1)
    return avg, high


def focus(x, ptr, temperature):
    """Mean response, variance and integrated velocity of a one-parameter attention family."""
    beta = temperature
    if (
        not 0 < beta < np.inf
        or np.ndim(x) != 2
        or np.shape(x)[1] != ptr[-1]
        or (np.diff(ptr) < 1).any()
    ):
        raise ValueError("Check times or grouping")
    loc = ptr[:-1]
    count = np.diff(ptr)
    maximum = np.maximum.reduceat(x, loc, axis=1)
    delta = x - np.repeat(maximum, count, axis=1)
    exp = np.exp(beta * delta)
    mass = np.add.reduceat(exp, loc, axis=1)
    u = np.add.reduceat(exp * delta, loc, axis=1) / mass
    v = np.add.reduceat(exp * delta * delta, loc, axis=1) / mass
    return maximum + u, np.maximum(v - u * u, 0), maximum + np.log(mass / count) / beta


def planes(whole, query, raw, ptr, ids, density=36.0):
    """Create controls with information about one or both kinds of fragment."""
    n = len(whole)
    if (
        whole.shape != (n,)
        or query.ndim != 2
        or query.shape[1] != n
        or not len(query)
        or raw.shape != (len(query) + 1, ptr[-1])
        or len(ptr) != n + 1
        or ptr[0] != 0
        or len(ids) < 4
        or len(np.unique(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= n
    ):
        raise ValueError("Check response dimensions")
    mean, best = response(raw, ptr)
    m, v, i = focus(raw, ptr, density)

    def single(a):
        return np.column_stack([a[ids], scale(a)[ids], contrast(a, whole)[ids]])

    by_question = detail(query, whole, ids)
    by_document = np.column_stack([single(t) for t in (mean[0], best[0], best[0] - mean[0])])

    def small(x, bg):
        # The maximum, average, residual and held-out gain of the best fragment.
        return detail(x, bg, ids)[:, [0, 1, 2, 5, 6, 8, 10, 11, 15, 20, 21, 23, 24]]

    both = np.column_stack([small(g[1:], g[0]) for g in (mean, best)])
    extra = np.column_stack(
        [np.column_stack([single(g[0]), small(g[1:], g[0])]) for g in (m, v, i)]
    )
    # Shared raw scores for a simple independent recall control over the full volume.
    attention = scale(best[1:]).max(0)
    broad = scale(whole) + scale(query).max(0) + scale(best[0]) + attention
    return dict(query=by_question, doc=by_document, both=both, field=extra), broad


def order_effect(u, prior):
    """Maximal contiguous improvements at several widths. Alternatives may repeat evidence."""
    v = np.asarray(u, dtype="f") * 0.1
    if v.ndim != 3 or v.shape[1:] != (32, 4) or prior.shape != (len(v),) or len(v) < 4:
        raise ValueError("Check channel shapes")
    z = []
    for channel in (1, 3):
        value = v[:, :, channel]
        for x in (value, value - value[:1], value - value[:4].max(0)):
            cs = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
            for width in (2, 4, 8, 16):
                a = (cs[:, width:] - cs[:, :-width]) / width
                z.append(a.max(1))
    w = np.exp(np.clip(prior - prior.max(), -45, 0))
    y = v[:, :, 2]
    base = (w @ y) / w.sum()
    for c in (0.0, 0.5, 1.0):
        x = y - c * base
        z.extend([x.max(1), x.std(1), np.maximum(x, 0).sum(1)])
    return np.column_stack(z)
