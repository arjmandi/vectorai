"""Independent paid cells. Only the addressed rows may be compared after shopping."""

from collections import Counter

import numpy as np

from .data import CACHE
from .guten import check
from .mango import DECODERS, MODES
from .mango_replay import offers
from .native import extension
from .papaya_order import prob
from .quince import NAMES
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "mint"
TEMPERATURE = (0.8, 1.0, 2.0)
TAGS = ("product", "average", "robust")


def direct(y, guess):
    n = len(y) - 1
    a, b = map(int, guess[1:3])
    grid = np.triu_indices(n)
    use = grid[1] - grid[0] < 30
    left, right = grid[0][use], grid[1][use] + 1
    s = (y[1 + left, 0] + y[right, 1]).astype("d")
    check(s.max() == guess[3] and s[(left == a) & (right == b)].item() == guess[3])
    law = np.exp((s - s.max())[:, None] / np.array(TEMPERATURE))
    val = 2 * np.maximum(0, np.minimum(b, right) - np.maximum(a, left)) / (b - a + right - left)
    return np.r_[np.ones(3) / law.sum(0), val @ law / law.sum(0)]


def risk(reply):
    out = extension("mint").risk(reply.ptr, reply.points, reply.answer)
    check(out.shape == (len(reply.answer), 6) and np.isfinite(out).all())
    check((out >= 0).all() and (out <= 1).all())
    chosen = np.unique(
        np.r_[
            0,
            len(out) - 1,
            np.arange(7, len(out), 257),
            np.argmin(np.diff(reply.ptr)),
            np.argmax(np.diff(reply.ptr)),
        ]
    )
    gap = 0.0
    for i in chosen:
        a, b = reply.ptr[i : i + 2]
        gap = max(gap, np.abs(out[i] - direct(reply.points[a:b], reply.answer[i])).max())
    check(gap < 1e-10)
    return out.reshape(-1, 8, 6), len(chosen), gap


def votes(reader, raw):
    n = reader.n
    i, j = np.indices((n, 8)).reshape(2, -1)
    packet = raw.reshape(-1, 7)
    terms = []
    for model in (reader.x.rich, reader.x.weak):
        p = model.after(i, j, packet)
        check(np.isfinite(p).all() and ((0 < p) & (p < 1)).all())
        pick = np.arange(len(i)) % 37 == 0
        check(np.array_equal(model.after(i[pick], j[pick], packet[pick]), p[pick]))
        terms.append(p.reshape(n, 8))
    return np.stack(terms)


def words(t):
    return len(t), Counter(t)


def overlap(a, b):
    if not a[0] or not b[0]:
        return 0.0
    return 2.0 * sum((a[1] & b[1]).values()) / (a[0] + b[0])


def affinity(paid, compact):
    n = len(paid)
    check(n == len(compact))
    f = np.zeros((n, 8, 8))
    c = np.empty((n, len(MODES), len(TAGS), 8))
    for i in range(n):
        for j in range(8):
            for k in range(j + 1):
                f[i, j, k] = f[i, k, j] = overlap(paid[i][j], paid[i][k])
            for m in range(len(MODES)):
                for t in range(len(TAGS)):
                    c[i, m, t, j] = overlap(paid[i][j], compact[i][m][t])
    return f, c


def agreements(d, q, x, replies, docs, tokenize):
    loc = offers(d, docs)
    i = np.arange(len(d["ids"]))
    leader = prob(q["source"][NAMES.index("blend_75")]).argmax(1)
    check(np.array_equal(x["leader"][0], leader))
    rows = []

    def bag(h, j, z):
        a, b = map(int, z[:2])
        text = docs[d["ids"][h, j]]
        check(0 <= a < b <= len(text))
        return words(tokenize(text[a:b]))

    for h, j in enumerate(leader):
        rows.append(
            [[bag(h, j, loc[m, h, j, DECODERS.index(t)]) for t in TAGS] for m in range(len(MODES))]
        )
    u = np.stack(
        [
            [d["choices"][m, i, leader, DECODERS.index(t), 5:7].min(1) for t in TAGS]
            for m in range(len(MODES))
        ]
    )
    nonempty = np.array([[[bool(b[0]) for b in a] for a in v] for v in rows])
    matrix = []
    top = []
    for r in replies:
        y = r.raw.reshape(-1, 8, 7)
        paid = [[bag(h, j, a) for j, a in enumerate(row)] for h, row in enumerate(y)]
        f, c = affinity(paid, rows)
        matrix.append(f)
        top.append(c)
    return dict(
        leader=leader,
        agreement=np.stack(matrix),
        affinity=np.stack(top),
        qoverlap=u,
        nonempty=nonempty,
    )


def file(stage):
    check(stage in ("pilot", "tune", "check"))
    return HOME / (stage + "-components.npz")


def reopen(stage):
    check_seals("MINT-" + stage.upper() + "-INPUTS")
    rows = table("mint_" + stage + "_inputs")
    f = file(stage)
    check({r["sha"] for r in rows} == {digest(f)})
    with np.load(f) as z:
        return dict(z)
