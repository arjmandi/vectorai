"""A download-free lexical baseline for compiling a new book.

Only the current words and chapter boundaries enter the diffusion.
The retained address records use a different recipe from the BookSum reader.
"""

from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix

from .story_signals import LEX, STOP


def vectors(units):
    """Sparse sentence vectors, with sublinear counts and smoothed IDF."""
    n = len(units)
    if n == 0:
        raise ValueError("Empty text")
    vocab = {}
    row, col, freq = [], [], []
    for i, unit in enumerate(units):
        terms = Counter(v.casefold() for v in LEX.findall(unit))
        for t, f in terms.items():
            if len(t) < 2 or t in STOP:
                continue
            row.append(i)
            col.append(vocab.setdefault(t, len(vocab)))
            freq.append(f)
    df = np.bincount(np.array(col, dtype=np.int64), minlength=len(vocab))
    idf = 0.25 + np.log((n + 1.0) / (df + 1.0))
    val = (1 + np.log(freq)) * idf[np.asarray(col, int)]
    x = coo_matrix((val, (row, col)), shape=(n, len(vocab))).tocsr()
    length = np.sqrt(x.multiply(x).sum(axis=1).A1)
    return x.multiply((1.0 / np.where(length > 0, length, 1))[:, None]).tocsr()


def fixed(x, section, b, alpha=0.72, tolerance=1e-6, iterations=128):
    """Return the response and a geometric a posteriori bound in the infinity norm."""
    b = np.asarray(b, float)
    n = x.shape[0]
    groups = np.asarray(section)
    if (
        not 0 <= alpha < 1
        or not 0 < tolerance < np.inf
        or type(iterations) is not int
        or iterations <= 0
        or not n
        or (n,) != b.shape
        or (n,) != groups.shape
        or not np.isfinite(b).all()
        or not np.isfinite(x.data).all()
        or (x.data < 0).any()
    ):
        raise ValueError("Invalid source field")
    connect = (groups[:-1] == groups[1:]).astype(float)
    cols = x.sum(0).A1
    inv = np.divide(1, cols, out=np.zeros_like(cols, dtype=float), where=cols > 0)
    degree = 1 + x.sum(1).A1 + np.r_[0, connect] + np.r_[connect, 0]
    xt = x.T.tocsr()
    u = b.copy()
    for step in range(1, iterations + 1):
        v = x @ (inv * (xt @ u)) + u
        v[1:] += connect * u[:-1]
        v[:-1] += connect * u[1:]
        v = (1 - alpha) * b + alpha * v / degree
        bound = np.max(np.abs(v - u)) * alpha / (1 - alpha)
        if not np.isfinite(bound):
            raise ArithmeticError("Unrepresentable field")
        if bound <= tolerance:
            return v, float(bound), step
        u = v
    raise ArithmeticError("Requested residual not reached")


def rates(edition, *, propagate=True):
    """Credit being similar to *other* sentences, with local reinforcement."""
    x = vectors(edition.units())
    diag = x.multiply(x).sum(1).A1
    reach = np.maximum(0, x @ x.sum(0).A1 - diag)
    b = np.log1p(reach) + 0.1
    b /= b.mean()
    if propagate:
        u, limit, steps = fixed(x, edition.section, b)
    else:
        u, limit, steps = b, 0.0, 0
    adj = x[1:].multiply(x[:-1]).sum(1).A1
    # Long references and one-word headers are rarely useful in the first view.
    length = np.minimum(1.0, np.minimum(edition.costs / 9, 64.0 / edition.costs))
    score = 0.5 * (b + u) * (0.25 + 0.75 * length)
    return score, adj, limit, steps
