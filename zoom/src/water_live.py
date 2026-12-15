"""A live finite positive-kernel search and an independent exhaustive audit of the result."""

from dataclasses import dataclass

import numpy as np

from .compass import unit
from .native import extension
from .water import Study

DENOM = 1 << 40
ERROR = 2.0**-28
MODES = (0, 1, 4)


def apportion(mass):
    """Largest remainder on binary64 normalized masses. Every unit is dyadic."""
    x = np.asarray(mass, dtype=np.float64)
    if x.ndim != 1 or not 1 <= x.size <= 256 or not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError("Check positive weights and dimension")
    raw = (x / x.sum()) * DENOM
    base = np.floor(raw).astype(np.int64)
    remaining = DENOM - base.sum()
    if not 0 <= remaining <= x.size:
        raise ArithmeticError("Cannot apportion unit mass")
    if remaining:
        idx = np.argsort(base - raw, kind="stable")[:remaining]
        base[idx] += 1
    if base.min() < 1 or base.sum() != DENOM:
        raise ValueError("Insufficient mass in at least one direction")
    return base / float(DENOM)


@dataclass(frozen=True)
class Request:
    kernel: np.ndarray
    weight: np.ndarray
    offset: np.ndarray
    scale: np.ndarray

    def arrays(self):
        return self.kernel, self.weight, self.offset, self.scale


def make_index(csr):
    """The native side derives the transpose from the original counts."""
    if (
        not csr.has_canonical_format
        or csr.shape[1] > 65536
        or csr.data.min() < 1
        or csr.data.max() > 65535
        or not np.all(np.floor(csr.data) == csr.data)
        or csr.nnz >= 2**31 - 1
    ):
        raise ValueError("Require sorted, positive integer passage counts and bounded types")
    return extension("water").Index(
        np.ascontiguousarray(csr.indptr, np.int32),
        np.ascontiguousarray(csr.indices, np.int32),
        np.ascontiguousarray(csr.data, np.int32),
        csr.shape[1],
    )


class Live(Study):
    def __init__(self, shared, packet):
        super().__init__(shared, packet)
        self.index = make_index(self.post.hist)
        self.freq = self.post.counts / float(self.post.counts.sum())
        self.scale = self.p.lam / self.t
        self.table = np.ascontiguousarray(self.table)
        self.transform = np.ascontiguousarray(self.transform)

    def form(self, query, ids):
        w = apportion(self.p.idf(ids))
        u = unit(query)
        if len(u) != len(w):
            raise ValueError("Check codes for each word")
        K = u @ self.table.T
        K *= self.t
        np.exp(K, out=K)
        norm = K @ self.freq
        K /= norm[:, None]
        a = ((w @ u) @ self.transform) @ self.p.coef.T + self.p.bias
        a += self.scale * (w @ np.log(norm))
        return Request(K, w, a, self.scale)

    def audit_finite(self, request, k=8):
        args = request.arrays()
        full = self.index.all(*args)
        ref = np.argsort(-full, kind="stable")[:k]
        direct = self.index.search(*args, k, -1, True)
        np.testing.assert_array_equal(ref, direct["ids"])
        np.testing.assert_array_equal(full[ref], direct["values"])
        q = len(request.weight)
        count = self.post.hist.nnz * q
        if direct["pairs"] != count or direct["opened"] != len(full):
            raise ArithmeticError("Incorrect direct price")
        products = q * len(self.table)
        data = []
        last = None
        for mode in MODES:
            r = self.index.search(*args, k, mode, True)
            np.testing.assert_array_equal(ref, r["ids"])
            np.testing.assert_array_equal(full[ref], r["values"])
            bound, visits = r["bounds"], r["visits"]
            breach = float(np.max(full - bound))
            if breach > 0 or not np.isfinite(bound).all():
                raise ArithmeticError("Upper bound exceeded")
            expected = np.flatnonzero(bound >= full[ref[-1]] - 2 * ERROR)
            np.testing.assert_array_equal(np.sort(visits), expected)
            np.testing.assert_array_equal(np.argsort(-bound, kind="stable")[: len(visits)], visits)
            pairs = int(q * self.post.width[visits].sum())
            if r["pairs"] != pairs or r["opened"] != len(visits):
                raise ArithmeticError("Opened passage count changed")
            if (r["set"] and not direct["set"]) or (r["order"] and not direct["order"]):
                raise ArithmeticError("Invalid close-score certificate")
            cost = pairs + self.post.hist.nnz + r["postings"]
            data.append(
                dict(
                    mode=mode,
                    k=k,
                    rows=q,
                    types=products,
                    pairs=count,
                    aggregate=self.post.hist.nnz,
                    postings=r["postings"],
                    verify=pairs,
                    cost=cost,
                    groups=len(full),
                    opened=len(visits),
                    forced=r["forced"],
                    fallbacks=r["fallbacks"],
                    set_cert=int(r["set"]),
                    order_cert=int(r["order"]),
                    breach=breach,
                    increase=0 if last is None else float((bound - last).max()),
                    fraction=cost / count,
                    combined=(cost + products) / (count + products),
                )
            )
            last = bound
        return full, ref, data
