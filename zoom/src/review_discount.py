"""A marked position prior, likelihood updates, and exact requests for the next group."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .discount_curve import compress, discounts, expected, posterior
from .review_spend import SCALE

WIDTH = 32
CUTS = np.arange(15, dtype="d")


def ranks(ids, readers):
    """The first 32 proposed documents, ranked in each of four static channels."""
    docs = np.asarray(ids)
    if docs.ndim != 2 or docs.shape[1] != WIDTH or docs.dtype.kind not in "iu" or len(readers) != 4:
        raise ValueError("Check proposal")
    rows = []
    for reader in readers:
        r = np.asarray(reader)
        if r.ndim != 2 or len(r) != len(docs) or r.shape[1] != 512 or r.dtype.kind not in "iu":
            raise ValueError("Check cheap rankings")
        s = np.argsort(r, axis=1)
        sorted_docs = np.take_along_axis(r, s, axis=1)
        if np.any(np.diff(sorted_docs, axis=1) == 0):
            raise ValueError("Duplicate document")
        found = np.stack([np.searchsorted(a, b) for a, b in zip(sorted_docs, docs, strict=True)])
        f = np.minimum(found, r.shape[1] - 1)
        hit = np.take_along_axis(sorted_docs, f, axis=1) == docs
        rows.append(np.where(hit, np.take_along_axis(s, f, axis=1) + 1, r.shape[1] + 1))
    return np.stack(rows, axis=2)


def features(rank):
    r = np.asarray(rank, "d")
    if (
        r.ndim != 3
        or r.shape[1:] != (WIDTH, 4)
        or r.min() < 1
        or r.max() > 513
        or not np.isfinite(r).all()
    ):
        raise ValueError("Invalid positions")
    pos = np.broadcast_to(np.arange(1, WIDTH + 1), r.shape[:2]).astype("d")
    agreement = (r <= 4).mean(-1)
    first = (r == 1).mean(-1)
    support = (1 / (60 + r) * (r <= 512)).sum(-1) * 16
    f = [
        -np.log(pos),
        1 / pos,
        (pos == 1).astype("d"),
        first,
        agreement,
        (r <= 16).mean(-1),
        support,
        support - support[:, :1],
        np.log(r).mean(-1),
        np.log(r).std(-1),
        np.log(r.min(-1)),
        (support - support[:, 3:4]),
    ]
    for y in np.moveaxis(r, 2, 0):
        f.extend([-np.log(y), 1 / y])
    p = np.stack(f, axis=-1)
    v = np.zeros((len(p), WIDTH + 1, p.shape[2] + 3))
    v[:, :WIDTH, : p.shape[-1]] = p
    v[:, -1, -3:] = np.column_stack([np.ones(len(r)), first[:, 0], support[:, 0] - support[:, 3]])
    return v


def labels(hit, count):
    h, n = np.asarray(hit), np.asarray(count)
    if (
        h.ndim != 2
        or h.dtype != bool
        or h.shape[1] != WIDTH
        or n.shape != (len(h),)
        or n.dtype.kind not in "iu"
        or np.any(h.sum(1) > n)
        or np.any(n <= 0)
    ):
        raise ValueError("Check relevance counts")
    v = h / discounts(10).cumsum()[np.minimum(n, 10) - 1, None]
    return np.column_stack([v, np.maximum(0.0, 1 - v.sum(1))])


def soft_prior(x, target, ridge=8.0):
    y = target.sum(1)
    rhs = np.einsum("ij,ijd->d", target, x)

    def loss(beta):
        z = x @ beta
        score = logsumexp(z, axis=1) @ y - rhs @ beta + 0.5 * ridge * (beta @ beta)
        grad = np.einsum("ij,ijd->d", softmax(z, axis=1) * y[:, None], x) - rhs + ridge * beta
        return score, grad

    result = minimize(
        loss,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1.0e-12, maxiter=400),
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def bins(z, n):
    if n not in (1, 2, 4, 8, 16) or not np.isfinite(z).all():
        raise ValueError("Check observation alphabet")
    return np.searchsorted(CUTS, z, side="right") // (16 // n)


@dataclass
class Forecast:
    beta: np.ndarray
    off: np.ndarray
    on: np.ndarray

    @classmethod
    def fit(cls, x, target, score):
        if (
            x.ndim != 3
            or target.shape != x.shape[:2]
            or score.shape != (len(x), WIDTH)
            or x.shape[1] != WIDTH + 1
            or not np.isfinite(x).all()
            or np.any(target < 0)
            or not np.isfinite(target).all()
        ):
            raise ValueError("Invalid calibration")
        z = bins(score, 16)

        def totals(weight):
            return np.bincount(z.ravel(), weights=weight.ravel(), minlength=16)

        positive = totals(target[:, :WIDTH])
        negative = totals(target.sum(1)[:, None] - target[:, :WIDTH])
        base = positive + negative + 1.0
        base /= base.sum()

        def smooth(weight):
            return (weight + 16 * base) / (weight.sum() + 16)

        return cls(soft_prior(x, target), smooth(negative), smooth(positive))

    def prior(self, x):
        return softmax(x @ self.beta, axis=1)

    def revise(self, prior, z, n=16, steps=0):
        return posterior(prior, compress(self.off, n), compress(self.on, n), bins(z, n), steps)

    def plan(self, prior, opened, widths, n=16, steps=0):
        p = self.revise(prior, opened, n, steps)
        return expected(p, compress(self.off, n), compress(self.on, n), widths, opened.shape[1])

    def all_ranks(self, prior, ids, z, n=16, steps=0):
        return np.stack(
            [
                np.lexsort((ids, -self.revise(prior, z[:, :i], n, steps)[:, :WIDTH]), axis=1)
                for i in range(z.shape[1] + 1)
            ],
            axis=1,
        )


def spend(value, widths, mean):
    v = np.asarray(value)
    w = np.asarray(widths)
    if (
        w.ndim != 1
        or not len(w)
        or w.dtype.kind not in "iu"
        or v.ndim != 2
        or v.shape[1] != len(w)
        or not 0 <= w.min() <= mean <= WIDTH
        or w.max() > WIDTH
    ):
        raise ValueError("Check queue")
    if not len(v) or len(v) > 4096 or not np.isfinite(v).all() or abs(v).max() > 1000:
        raise ValueError("Check utility")
    # Exact integer Bellman recursion independent of the prior 32-question limit.
    # Scale the cost axis by the greatest common divisor of admissible purchases.
    unit = max(int(np.gcd.reduce(w)), 1)
    cap = int(mean * len(v)) // unit
    c = w.astype("i8") // unit
    rhs = np.arange(cap + 1)[None, :] - c[:, None]
    idx = np.where(rhs >= 0, rhs, cap + 1)
    impossible = -(2**60)
    gain = np.rint(v * SCALE).astype("i8")
    path = np.empty((len(v), cap + 1), "i2")
    dp = np.full(cap + 2, impossible, "i8")
    dp[0] = 0
    for i, row in enumerate(gain):
        trial = dp[idx] + row[:, None]
        path[i] = trial.argmax(0)
        dp[:-1] = np.maximum(impossible, trial.max(0))
    rest = int(dp.argmax())
    chosen = np.empty(len(v), "i")
    for i in reversed(range(len(v))):
        pick = path[i, rest]
        chosen[i] = w[pick]
        rest -= int(c[pick])
    assert rest == 0
    assert chosen.sum() <= len(v) * mean
    return chosen


def direct_observations(x, opened):
    """Cheap relative ranks and, when purchased, only the actually visible scores."""
    n = len(x)
    indices = [0, 1, 3, 7, 15, 23, 31]
    f = [x[:, indices, :-3].reshape(n, -1)]
    if opened.size:
        q = np.sort(opened, axis=1)[:, ::-1]
        f.extend(
            [
                opened,
                q,
                q - q[:, :1],
                q.std(1)[:, None],
                (q[:, 0] - q[:, 1])[:, None],
                softmax(opened, axis=1),
            ]
        )
    return np.hstack(f)
