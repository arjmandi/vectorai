"""A water-filling upper bound for a positive token kernel. The support floors use postings."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .compass import unit

SHIFTS = ("zero", "geometric", "arithmetic")
LIST = (0, 1, 4, 16, 64, 256)
TOLERANCE = 1e-9


def water(total, floors, weight):
    """Maximize a weighted sum of logs, fixing the weighted total and component floors."""
    if (
        total.ndim != 1
        or floors.ndim != 2
        or weight.ndim != 1
        or floors.shape != (len(weight), len(total))
        or not total.size
        or not weight.size
        or total.min() <= 0
        or floors.min() < 0
        or weight.min() <= 0
        or not all(np.isfinite(z).all() for z in (total, floors, weight))
        or abs(weight.sum() - 1) > 1e-11
    ):
        raise ValueError("Check positive kernel and normalized weights")
    paid = weight @ floors
    if np.any(paid > total * (1 + 1e-11)):
        raise ValueError("Infeasible floor total")
    result = np.log(total)
    cols = np.flatnonzero(floors.max(axis=0) > total)
    if not len(cols):
        return result
    idx = np.argsort(-floors[:, cols], axis=0, kind="stable")
    pos = np.arange(len(cols))
    active = cols.copy()
    share = np.ones_like(total)
    mass = total.copy()
    fixed = np.zeros_like(total)
    for j in range(len(weight) - 1):
        row = idx[j, pos]
        floor = floors[row, active]
        constrained = floor * share[active] > mass[active]
        if not constrained.any():
            break
        pos = pos[constrained]
        active = active[constrained]
        rows = row[constrained]
        amt = weight[rows]
        values = floor[constrained]
        share[active] -= amt
        mass[active] -= amt * values
        fixed[active] += amt * np.log(values)
    remaining = mass[cols] / share[cols]
    if np.any(remaining <= 0):
        raise ArithmeticError("Unresolved cancellation")
    result[cols] = fixed[cols] + share[cols] * np.log(remaining)
    return result


def compare(bound, score, k, extra=TOLERANCE):
    if (
        score.ndim != 1
        or bound.shape != score.shape
        or not 1 <= k <= len(score)
        or not np.isfinite(bound).all()
        or not np.isfinite(score).all()
        or extra < 0
    ):
        raise ValueError("Check ranking")
    if np.any(score > bound + extra):
        raise ArithmeticError("A score exceeds its bound")
    true = np.argsort(-score, kind="stable")[:k]
    proxy = np.argsort(-bound, kind="stable")[:k]
    overlap = np.isin(proxy, true).sum()
    cutoff = score[true[-1]]
    keep = bound + extra >= cutoff
    actual = np.argsort(-np.where(keep, score, -np.inf), kind="stable")[:k]
    if not np.array_equal(true, actual):
        raise ArithmeticError("Changed answer")
    return keep, int(overlap), float(cutoff)


@dataclass(frozen=True)
class Posts:
    hist: sparse.csr_matrix
    posting: sparse.csr_matrix
    ids: np.ndarray
    counts: np.ndarray
    df: np.ndarray
    n: np.ndarray
    width: np.ndarray

    @classmethod
    def from_packet(cls, p):
        if p.mode != "tilt" or p.ids is None or p.ptr is None or np.any(p.lam < 0):
            raise ValueError("A nonnegative finite-strength record is required")
        lengths = np.diff(p.ptr)
        values, inv = np.unique(p.ids, return_inverse=True)
        paragraphs = np.repeat(np.arange(len(lengths)), lengths)
        hist = sparse.csr_matrix(
            (np.ones(len(p.ids)), (paragraphs, inv)), shape=(len(lengths), len(values))
        )
        hist.sum_duplicates()
        hist.sort_indices()
        posting = hist.T.tocsr()
        cnt = np.bincount(inv)
        df = np.diff(posting.indptr)
        np.testing.assert_array_equal(df, p.df[values])
        return cls(hist, posting, values, cnt, df, lengths, np.diff(hist.indptr))

    def reveal(self, kernel, order, limit):
        if limit < 0 or order.shape != kernel.shape or self.posting.shape[0] != kernel.shape[1]:
            raise ValueError("Wrong lookup dimensions")
        if not limit:
            return np.zeros((len(order), len(self.n))), 0
        take = order[:, :limit]
        selected = np.take_along_axis(kernel, take, axis=1)
        p = np.arange(len(order) + 1) * take.shape[1]
        a = sparse.csr_matrix((selected.ravel(), take.ravel(), p), shape=kernel.shape)
        sums = (a @ self.posting).toarray()
        return sums / self.n, int(self.df[take].sum())


class Study:
    def __init__(self, shared, packet):
        if shared.digest() != packet.binding:
            raise ValueError("Dictionary mismatch")
        self.p = packet
        self.post = Posts.from_packet(packet)
        self.table = shared.table[self.post.ids].astype(float)
        self.transform = shared.query[:, : packet.coef.shape[1]].astype(float)
        self.t = float(np.sqrt(shared.width) / 2)

    def inputs(self, query, ids):
        u = unit(query)
        w = self.p.idf(ids)
        if len(u) != len(w):
            raise ValueError("Check codes for each word")
        w = w / w.sum()
        v = self.t * (u @ self.table.T)
        k = np.exp(v)
        a = ((w @ u) @ self.transform) @ self.p.coef.T + self.p.bias
        mass = (self.post.hist @ k.T) / self.post.n[:, None]
        factor = self.p.lam / self.t
        direct = a + factor * (np.log(mass) @ w)
        return w, v, k, a, factor, direct

    def audit(self, query, ids, score, k=8):
        w, v, kernel, a, factor, direct = self.inputs(query, ids)
        difference = float(np.abs(score - direct).max())
        if difference > TOLERANCE * 0.1:
            raise ArithmeticError("Independent direct path changed")
        match = np.argsort(-v, axis=1, kind="stable")
        terms = len(w)
        full = int(terms * self.post.hist.nnz)
        vocab = terms * len(self.table)
        probes = self.post.counts / float(self.post.counts.sum())
        constants = {
            "zero": np.zeros(terms),
            "geometric": v @ probes,
            "arithmetic": np.log(kernel @ probes),
        }
        direct_order = np.argsort(-direct, kind="stable")[:k]
        original = np.argsort(-score, kind="stable")[:k]
        records = []
        for shift in SHIFTS:
            d = constants[shift]
            shifted = kernel / np.exp(d)[:, None]
            off = a + factor * (w @ d)
            total = (self.post.hist @ (w @ shifted)) / self.post.n
            prior = None
            for top in LIST:
                floors, work = self.post.reveal(shifted, match, top)
                plain = water(total, floors, w)
                bound = off + factor * plain
                difference_upper = float(np.max(score - bound))
                movement = float(np.max(bound - prior)) if prior is not None else 0.0
                if movement > TOLERANCE:
                    raise ArithmeticError("Relaxation grew after adding constraints")
                keep, common, cutoff = compare(bound, score, k)
                extra = int(self.post.width[keep].sum() * terms)
                spent = int(self.post.hist.nnz + work + extra)
                records.append(
                    dict(
                        name=f"{shift}_{top:03d}",
                        normalization=shift,
                        limit=top,
                        terms=terms,
                        k=k,
                        vocabulary=vocab,
                        positions=int(terms * self.post.n.sum()),
                        full=full,
                        aggregate=self.post.hist.nnz,
                        postings=work,
                        verify=extra,
                        work=spent,
                        ratio=spent / full,
                        combined=(spent + vocab) / (full + vocab),
                        paragraphs=len(keep),
                        revisit=int(keep.sum()),
                        first=int(common),
                        same=int(common == k),
                        cutoff=cutoff,
                        slack=float(np.mean(bound - score)),
                        breach=difference_upper,
                        growth=movement,
                        direct_error=difference,
                        changed=int(not np.array_equal(direct_order, original)),
                    )
                )
                prior = bound
        return records
