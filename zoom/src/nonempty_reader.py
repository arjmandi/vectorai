"""Convert fitted potentials into conditional span forecasts and nested views."""

import numpy as np
from scipy.special import expit

from .nonempty_fit import classification, law
from .obligation import odds, transitions


def post(book, margin, p):
    z = -np.expm1(np.add.reduceat(np.log1p(-p), book.ptr[:-1], axis=0))
    if z.min() <= 0:
        raise ValueError("Empty hypothesis")
    return np.minimum(1.0, margin / np.repeat(z, np.diff(book.ptr), axis=0))


def versions(code):
    if classification(code) == "direct":
        return [
            f"{code}_{depend}_{method}" for depend in ("off", "4.0") for method in ("raw", "post")
        ]
    return [code]


def cast(book, features, unary, k, version, base):
    pieces = version.split("_")
    code = "_".join(pieces[:2])
    if classification(code) == "direct":
        _, _, edge, method = pieces
        margin = np.clip(expit(features.scatter(unary)), 1.0e-12, 1.0 - 1.0e-12)
        p, q = transitions(margin, np.zeros_like(margin), book.ptr, edge)
        answer = margin if method == "raw" else post(book, margin, p)
    else:
        d = law(unary, k, features.cuts)[0]
        margin = features.scatter(d[2])
        p = features.scatter(d[4])
        q = features.scatter(d[5])
        answer = features.scatter(d[0]) if classification(code) != "ordinary" else margin
    clipped = ((p < 1.0e-200) | (q > 1 - 1.0e-14)).sum()
    p = np.clip(p, 1.0e-200, 1 - 1.0e-14)
    q = np.clip(q, 1.0e-200, 1 - 1.0e-14)
    if np.min(q - p) < 0.0 or not np.isfinite(answer).all() or np.max(answer) > 1.0 + 1.0e-10:
        raise ArithmeticError("Invalid span report")
    return {
        **base,
        "p": p,
        "q": q,
        "prob": margin,
        "raw": odds(margin),
        "score": np.minimum(answer, 1.0),
        "clipped": int(clipped),
    }


def independent(x):
    p = np.clip(x["prob"], 1.0e-200, 1.0 - 1.0e-14)
    return {**x, "p": p, "q": p}
