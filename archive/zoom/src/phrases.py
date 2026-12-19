"""Use independent document and question encoders. Answer strings come from source offsets."""

import numpy as np


def projection(doc_cov, query_cov=None, ridge=1e-6):
    """Primal/dual bases for a nested sequence of rank-constrained bilinear approximations."""
    d = len(doc_cov)
    s = np.eye(d)
    inv = s
    if query_cov is not None:
        w, r = np.linalg.eigh(query_cov.astype("d"))
        scales = (np.maximum(w, 0) + ridge * w.max()) ** 0.5
        s = (r * scales) @ r.T
        inv = (r / scales) @ r.T
    vals, v = np.linalg.eigh(s @ doc_cov @ s)
    v = v[:, ::-1]
    return (s @ v).astype("f"), (inv @ v).astype("f"), vals[::-1]


def quantize(x, bits):
    """Symmetric row quantization. Return actual integer payload and float16 scale."""
    if bits not in (4, 8):
        raise ValueError(bits)
    if bits == 4 and x.shape[-1] % 2:
        raise ValueError("packed dimension must be even")
    lim = 2 ** (bits - 1) - 1
    scale = (abs(x).max(-1, keepdims=True) / lim).clip(min=1e-6).astype("e")
    code = np.rint(x / scale).clip(-lim, lim).astype("i1")
    if bits == 4:
        code = (code + 8).astype("u1")
        code = code[..., ::2] * 16 + code[..., 1::2]
    return code, scale


def decode(code, scale):
    if code.dtype == np.int8:
        return code * scale.astype("f")
    out = np.empty((*code.shape[:-1], code.shape[-1] * 2), "f")
    out[..., ::2] = code // 16
    out[..., 1::2] = code % 16
    return (out - 8) * scale.astype("f")


def spans(scores, offsets, limit=30):
    """Best legal contiguous span and margins for each question on one passage."""
    # scores are [questions, 2, passage tokens]. Never span two source records.
    a, b = scores[:, 0], scores[:, 1]
    n, m = a.shape
    end = np.pad(b, ((0, 0), (0, limit - 1)), constant_values=-np.inf)
    pair = a[:, :, None] + np.lib.stride_tricks.sliding_window_view(end, limit, axis=1)
    mat = pair.reshape(n, -1)
    idx = np.arange(n)
    best = mat.argmax(1)
    v = mat[idx, best].copy()
    mat[idx, best] = -np.inf
    gap = v - np.maximum(-1e3, mat.max(1))
    i = best // limit
    j = i + best % limit
    return np.column_stack([offsets[i, 0], offsets[j, 1], v, gap, a[idx, i], b[idx, j], 1 + j - i])


def score_docs(docs, ptr, offsets, queries, candidates):
    """Batch all requests touching a particular passage to reuse its matrix."""
    out = np.empty((*candidates.shape, 7), "f")
    q, r = np.indices(candidates.shape)
    p = candidates.ravel()
    ix = p.argsort()
    points = np.r_[0, np.flatnonzero(np.diff(p[ix])) + 1, len(ix)]
    for lo, hi in zip(points[:-1], points[1:], strict=True):
        group = ix[lo:hi]
        page = p[group[0]]
        use = q.ravel()[group]
        sl = slice(*ptr[page : page + 2])
        doc = docs[sl].astype("f", copy=False)
        scores = (queries[use].reshape(-1, doc.shape[1]) @ doc.T).reshape(len(use), 2, -1)
        out[use, r.ravel()[group]] = spans(scores, offsets[sl])
    return out


def balanced_projection(A, B, values, width, rotation=True):
    """Split singular values between the two sides. Optionally rotate in 32-D bands."""
    from scipy.linalg import hadamard

    if width > len(values) or width % 32:
        raise ValueError(width)
    size = values[:width].clip(min=1e-12) ** 0.25
    left = A[:, :width] / size
    right = B[:, :width] * size
    if rotation:
        H = hadamard(32).astype("f") / 32**0.5
        left = (left.reshape(len(A), -1, 32) @ H).reshape(len(A), width)
        right = (right.reshape(len(B), -1, 32) @ H).reshape(len(B), width)
    return left.astype("f"), right.astype("f")


def bands(x, policy):
    """Actual packed bytes include every band scale. Return decoded values for replay."""
    out = np.empty_like(x)
    cost = 0
    start = 0
    for end, bits in policy:
        if start >= x.shape[-1]:
            break
        end = min(end, x.shape[-1])
        part = x[..., start:end]
        if bits == 16:
            v = part.astype("e")
            cost += v.nbytes
            out[..., start:end] = v
        else:
            c, r = quantize(part, bits)
            cost += c.nbytes + r.nbytes
            out[..., start:end] = decode(c, r)
        start = end
    if start != x.shape[-1]:
        raise ValueError("Incomplete band plan")
    return out, cost
