"""Two separated writing sites over a translation-invariant interval background."""

import numpy as np

from .beacon import require
from .dice import TOTAL

SIZES = ((4096, 30), (65536, 30), (1048576, 30), (65536, 128), (65536, 512))
SEPARATIONS = ("wide", "one")


def design(n, k, case):
    require(
        type(n) is int and type(k) is int and 8 <= k <= 512 and 8 * k <= n and case in SEPARATIONS,
        "Bad geometry",
    )
    lengths = range(1, k + 1, 2)
    base = sum(n - width + 1 for width in lengths)
    length = k // 4
    first = n // 4
    second = 3 * n // 4
    left = (TOTAL - base) // (3 if case == "wide" else 2)
    right = 2 * left if case == "wide" else left + 1
    if base + left + right > TOTAL:
        left -= 1
        right -= 1
    require(
        right > left > 2 * (k + length) * len(lengths)
        and base + left + right <= TOTAL
        and first >= k
        and second + length + k <= n
        and second - first - length >= k,
        "Insufficient separation or primary mass",
    )
    return dict(
        n=n,
        k=k,
        case=case,
        length=length,
        background=base,
        first=first,
        second=second,
        left=left,
        right=right,
        stake=base + left + right,
        margin=right - left,
    )


def create(d):
    require(d == design(d["n"], d["k"], d["case"]), "Invalid integer weights")
    n, k = d["n"], d["k"]
    p = np.array([0, n])
    w = np.zeros((n, k), np.int32)
    w[:, ::2] = 1
    for a in range(1, k):
        w[n - a, a:] = 0
    w[d["first"], d["length"] - 1] += d["left"]
    w[d["second"], d["length"] - 1] += d["right"]
    require(w.sum() == d["stake"], "Wrong total")
    return w, p


def check_result(d, out):
    require(out.shape == (1, 8), "Wrong number of intervals")
    a, b, c, u, x, v, y, m = map(int, out[0])
    correct = a == d["second"] and b - a == d["length"]
    require(c == int(v < 0 or u * y > v * x) and (not c or correct), "False acceptance")
    return dict(
        start=a,
        end=b,
        correct=int(correct),
        certified=c,
        numerator=u,
        upper=x,
        rival=v,
        lower=y,
        rival_length=m,
    )
