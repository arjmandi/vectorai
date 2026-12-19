"""A title-specific inverse problem for cheaply querying its fixed paragraph space."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .library_search import matrix, tokens


def finite(a):
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Check passage vectors")


def idf(tf):
    d = np.diff(tf.indptr)
    return (np.log((tf.shape[1] + 1) / (d + 0.5)).astype("f") + 1).astype("f")


def dictionary(tf):
    """Undo the extra retrieval IDF in the precompiled cosine denominator."""
    if (
        not sparse.isspmatrix_csr(tf)
        or not np.isfinite(tf.data).all()
        or tf.data.min(initial=0) < 0
    ):
        raise ValueError("Need a nonnegative CSR index")
    y = tf.copy().astype("f")
    y.data /= np.repeat(idf(tf), np.diff(tf.indptr))
    return y.T.tocsr()


def queries(book, ask):
    y = matrix([tokens(s)[1] for s in ask], book.vocab[1], False)
    value = idf(book.saved["tfidf"])
    y.data = (1 + np.log(y.data)) * value[y.indices]
    n = np.sqrt(np.asarray(y.power(2).sum(1)).reshape(-1))
    y.data /= np.repeat(np.maximum(n, 1e-12), np.diff(y.indptr))
    return y


def length(x):
    return float(np.sqrt(np.einsum("ij,ij->", x, x, dtype="d", optimize=False)))


@dataclass
class State:
    step: int
    h: np.ndarray
    residual: float
    error_bound: float
    objective: float


def learn(x, d, penalty, points):
    """Krylov iterates of the common dual system for all response coordinates."""
    finite(d)
    if not (
        sparse.isspmatrix_csr(x)
        and len(d) == x.shape[0]
        and np.isfinite(x.data).all()
        and np.isfinite(penalty)
        and penalty > 0
    ):
        raise ValueError("Check incidence matrix and ridge penalty")
    marks = np.asarray(points)
    if (
        marks.ndim != 1
        or not marks.size
        or marks.dtype.kind not in "iu"
        or marks.min() < 1
        or np.any(marks[1:] <= marks[:-1])
    ):
        raise ValueError("Require strictly increasing iteration counts")
    v = np.ascontiguousarray(d - d.mean(0), dtype=x.dtype)
    t = x.T.tocsr()
    alpha = np.zeros_like(v)
    r = v.copy()
    p = r.copy()
    rr = length(r) ** 2
    for step in range(1, int(marks[-1]) + 1):
        if rr > 0:
            response = t @ p
            h = x @ response + penalty * p
            denom = length(response) ** 2 + penalty * length(p) ** 2
            if denom > 0:
                rate = rr / denom
                alpha += rate * p
                r -= rate * h
                val = length(r) ** 2
                p = r + (val / rr) * p
                rr = val
            else:
                rr = 0
        if step in marks:
            model = t @ alpha
            residual = x @ model - v
            delta = length(residual + penalty * alpha)
            bound = delta / (2 * np.sqrt(penalty))
            objective = 0.5 * (length(residual) ** 2 + penalty * length(model) ** 2)
            yield State(step, model, delta, float(bound), float(objective))


def packed(h):
    finite(h)
    y = h.astype("f2")
    finite(y)
    return y


def apply(q, h):
    """Only materialize the token rows purchased by the words of this request."""
    if q.shape[1] != len(h) or not sparse.isspmatrix_csr(q) or not np.isfinite(q.data).all():
        raise ValueError("Unmatched term index")
    used, loc = np.unique(q.indices, return_inverse=True)
    view = sparse.csr_matrix((q.data, loc, q.indptr), shape=(q.shape[0], len(used)))
    return view @ h[used].astype("f")


def diffuse(x, d, penalty, time, steps):
    """Small-scale reference for the continuous meaning of the field."""
    if not np.isfinite(time) or time < 0 or type(steps) is not int or steps <= 0 or penalty <= 0:
        raise ValueError("Check integration grid")
    t = x.T.tocsr()
    y = d - d.mean(0)
    h = np.zeros((x.shape[1], d.shape[1]), "d")
    for _ in range(steps):
        h += (time / steps) * (t @ (y - x @ h) - penalty * h)
    return h
