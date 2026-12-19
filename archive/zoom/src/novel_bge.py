"""Model-independent parity checks and whole-edition dot products."""

import numpy as np

from .novel_control_data import BGE, PIN, TOP, WORK, check, check_file
from .novel_control_place import EXTERNAL

STORAGE = WORK / "large"
LEVELS = ("fp32", "fp16")
CHANNELS = ("blocks", "paragraphs")
PROBE_WIDTHS = (8, 56, 63, 64, 65, 128, 352, 512)
DIM = 1024
PREFIX = "novel_bge_"


def verified_files():
    for name in PIN:
        check_file(BGE / name, name)


def probes(doc):
    """Fixed layouts cover masked, full and mixed lengths, without a label."""
    for j, w in enumerate(PROBE_WIDTHS):
        lengths = np.array([3, min(23, w - 2), w - 1, w])
        ix = np.arange(w)[None, :]
        ids = np.zeros((4, w), dtype="i")
        for r, n in enumerate(lengths):
            a = 0 if r == 3 and w == 352 else 937 * j + 335 * r
            ids[r, :n] = np.r_[101, doc.tokens[a : a + n - 2], 102]
        mask = ix < lengths[:, None]
        check(np.all(ids[~mask] == 0) and np.all(ids[:, 0] == 101))
        yield ids, mask
    q = doc.queries
    v = sorted(q, key=len)
    selected = [v[i] for i in (0, len(v) // 4, len(v) // 2, -1)]
    w = max(map(len, selected))
    ids = np.zeros((4, w), dtype="i")
    for j, row in enumerate(selected):
        ids[j, : len(row)] = row
    yield ids, np.arange(w) < np.array(list(map(len, selected)))[:, None]


def unit(x):
    z = x.astype(float)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    check(x.ndim == 2 and (norm > 0).all() and np.isfinite(norm).all())
    return z / norm


def deviations(x, ref):
    check(x.shape == ref.shape and x.ndim == 2 and x.shape[1] == DIM)
    a = unit(x)
    b = unit(ref)
    rel = np.linalg.norm(x.astype(float) - ref, axis=1) / np.linalg.norm(ref.astype(float), axis=1)
    return float(rel.max()), float(abs(a @ a.T - b @ b.T).max())


def qualify(mode, x, repeated, alter, ref):
    check(mode in LEVELS)
    r, c = deviations(x, ref)
    m, d = deviations(alter, x)
    eq = np.array_equal(x, repeated)
    rt, ct = (0.001, 0.001) if mode == "fp32" else (0.01, 0.005)
    return dict(
        relative=r,
        cosine=c,
        masked_relative=m,
        masked_cosine=d,
        repeat=int(eq),
        passed=int(eq and max(r, m) < rt and max(c, d) < ct),
    )


def comparisons(q, d, ptr=None):
    """Rows are instructed then plain. Maxima come after per-piece normalization."""
    check(q.shape[1] == d.shape[1] and len(q) > 0 and len(q) % 2 == 0 and len(d) > 0)
    unit_q, unit_d = unit(q), unit(d)
    ip = q.astype(float) @ d.astype(float).T
    cosine = unit_q @ unit_d.T
    check((abs(cosine) <= 1 + 1e-10).all() and np.isfinite(ip).all())
    if ptr is not None:
        check(ptr.ndim == 1 and ptr[0] == 0 and ptr[-1] == len(d) and (np.diff(ptr) > 0).all())
        cosine = np.maximum.reduceat(cosine, ptr[:-1], axis=1)
        ip = np.maximum.reduceat(ip, ptr[:-1], axis=1)
    return dict(zip(EXTERNAL, (*np.split(cosine, 2), *np.split(ip, 2)), strict=True))


def margins(scores):
    check(scores.ndim == 2 and np.isfinite(scores).all() and scores.shape[1] > TOP)
    t = np.partition(-scores, (TOP - 1, TOP), axis=1)
    gap = t[:, TOP] - t[:, TOP - 1]
    check((gap >= 0).all())
    return dict(
        ties=int((gap == 0).sum()),
        tiny=int((gap < 1e-6).sum()),
        minimum=float(gap.min()),
        median=float(np.median(gap)),
    )
