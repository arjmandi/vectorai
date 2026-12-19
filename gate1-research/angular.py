"""Adaptive angular measurements. Both ends select candidate pairs from the paid prefix."""

import numpy as np

MASS = 1 << 20
SCALE = 16384
PROB = 4096
MAX = 48
GRID = 256
LIMIT = 8 * GRID
SLOPES = (4, 8, 16, 32)


def geometry(p, d):
    """Integer public Gram data, so score updates do not depend on device math."""
    g = p["groups"]
    out = np.empty((*g.shape, g.shape[1]), "i2")
    for start in range(0, len(g), 16):
        ix = slice(start, start + 16)
        v = d[g[ix]].astype("f8")
        out[ix] = np.rint(SCALE * (v @ v.transpose(0, 2, 1))).clip(-SCALE, SCALE)
    z = np.arange(-LIMIT, LIMIT + 1) / GRID
    uniform = 1.0 / (1.0 + np.exp(-np.asarray(SLOPES)[:, None] * z[None, :]))
    likelihood = np.rint(PROB * uniform).clip(1, PROB - 1).astype("i2")
    return dict(gram=out, likelihood=likelihood)


def distribute(weights, valid):
    available = MASS - valid.sum(1, keepdims=True)
    total = weights.sum(1, keepdims=True)
    # Rounded CDF is deterministic. A positive floor keeps every valid alternative viable.
    mass = (np.cumsum(weights, axis=1) * available + total // 2) // total
    return np.diff(mass, axis=1, prepend=0) + valid


def similarities(g, x, p, d):
    q = []
    for j in range(0, len(g), 64):
        v = d[p["groups"][g[j : j + 64]]]
        q.append(np.einsum("nd,nkd->nk", x[j : j + 64], v))
    return np.concatenate(q)


def survey(
    p,
    g,
    count,
    *,
    cos=None,
    bits=None,
    slope=8,
    batch=8,
    priority="second",
    profile="active",
    trace=None,
):
    """Read or write one bit per chosen query. The site and two directions are implicit."""
    n = len(g)
    if (cos is None) == (bits is None) or count > MAX * n or count < 0 or batch < 1:
        raise ValueError("Invalid angular observations")
    if cos is not None:
        bits = np.empty(count, "u1")
    elif len(bits) != count or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Bad angular bitstream")
    valid = p["valid"][g]
    initial = 2 * p["hist"][g].astype("i8") + 1
    if profile == "broad":
        initial = np.rint(32 * np.sqrt(initial)).astype("i8")
    elif profile != "active":
        raise ValueError("Unknown prior")
    q = distribute(initial * valid, valid)
    width = q.shape[1]
    if width <= MAX or np.any(valid.sum(1) <= MAX):
        raise ValueError("Insufficient candidate directions")
    seen = np.zeros((n, width, width), bool)
    diagonal = np.arange(width)
    seen[:, diagonal, diagonal] = True
    used = np.zeros(n, int)
    order = np.arange(n)
    table = p["likelihood"][SLOPES.index(slope)]
    size = (n + batch - 1) // batch
    j = 0
    while j < count:
        first = q.argmax(1)
        available = np.where(seen[order, first], -1, q)
        second = available.argmax(1)
        benefit = available[order, second]
        if priority == "entropy":
            benefit = MASS * MASS - (q * q).sum(1)
        elif priority == "uncertain":
            benefit = MASS - q[order, first]
        elif priority != "second":
            raise ValueError("Unknown location strategy")
        benefit[used >= MAX] = -1
        number = min(count - j, size, int((used < MAX).sum()))
        if number <= 0:
            raise RuntimeError("No direction remains")
        rows = np.argsort(-benefit, kind="stable")[:number]
        a, b = first[rows], second[rows]
        if not valid[rows, b].all() or np.any(seen[rows, a, b]):
            raise ValueError("Degenerate comparison")
        seen[rows, a, b] = seen[rows, b, a] = True
        ia = p["gram"][g[rows], a].astype("i8")
        ib = p["gram"][g[rows], b].astype("i8")
        denominator = (SCALE - ia[np.arange(number), b]).clip(1)[:, None]
        index = ((ia - ib) * GRID + denominator // 2) // denominator
        positive = table[index.clip(-LIMIT, LIMIT) + LIMIT].astype("i8")
        if cos is not None:
            bits[j : j + number] = cos[rows, a] >= cos[rows, b]
        outcome = bits[j : j + number]
        if trace is not None:
            trace(rows, a, b, q, positive, outcome)
        prob = np.where(outcome[:, None], positive, PROB - positive)
        q[rows] = distribute(q[rows] * prob, valid[rows])
        j += number
        used[rows] += 1
    return bits, q, used
