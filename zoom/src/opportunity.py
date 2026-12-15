"""Price a finite experiment on answer spans by its *pre*-observation value."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

STRENGTH = (3.0, 9.0, 12.0, 14.0)
BINS = 3 * (len(STRENGTH) + 1)
WIDTHS = (64, 96, 128, 384)
QUESTION = (2054, 2040, 2129, 2043, 1999, 2073, 2029, 1996, 2339)


def signal(cheap, reply):
    """Integer category of a paid response. All coordinates are source characters."""
    q, r = np.asarray(cheap), np.asarray(reply)
    if q.shape[-1] != 2 or r.shape[-1] < 4 or not np.isfinite(r).all() or not np.isfinite(q).all():
        raise ValueError("Malformed observation")
    if np.any(q[..., 0] >= q[..., 1]) or np.any(r[..., 0] >= r[..., 1]):
        raise ValueError("Empty quotation")
    exact = (q == r[..., :2]).all(-1)
    overlap = (q[..., 0] < r[..., 1]) & (q[..., 1] > r[..., 0])
    strength = np.searchsorted(STRENGTH, r[..., 2] - 0.5 * r[..., 3], side="right")
    return (3 * strength + overlap.astype(int) + exact.astype(int)).astype("i")


def information(a, depth):
    """No observed reply, answer label, source index or question ID is passed to the estimator."""
    p = np.asarray(a["prior"], "d")
    n, k = p.shape
    x = np.asarray(a["head"], "d")
    if x.shape != (n, k, 6) or k not in (1, 2, 4, 8):
        raise ValueError("Invalid pointer tensor")
    visible = np.arange(k)[None, :] < np.broadcast_to(np.asarray(depth), (n,))[:, None]
    if np.any(~visible[:, 0]) or not np.isfinite(x[visible]).all() or not np.isfinite(p).all():
        raise ValueError("Check revealed address features")
    x = np.where(visible[:, :, None], x, 0.0)
    lengths = np.asarray(a["lengths"])
    if lengths.shape != p.shape or lengths.min() < 1:
        raise ValueError("Invalid document lengths")
    pos, stop, raw, conf, gap, center = x.transpose(2, 0, 1)
    size = stop - pos
    nquestion = a["question"][:, None]
    wb = p + 2 * raw
    lead = a["lead"][:, None]
    logits = np.where(visible, wb, -1000)
    rank = np.argsort(np.argsort(-logits, axis=1, kind="stable"), axis=1, kind="stable")
    strong = np.sort(logits, axis=1)[:, -1:]
    second = np.sort(logits, axis=1)[:, -2:-1] if k > 1 else strong - 6
    second = np.where(second > -900, second, strong - 6)
    token = a["initial"]
    last = a["last"]
    rank0 = np.arange(k)[None, :]
    # Explicit bounded scales permit one shared fit over different numbers of open candidates.
    features = [
        p / 5,
        (p - p[:, :1]) / 6,
        rank0 / 5,
        (rank0 == 0),
        (rank == 0),
        (rank == 1),
        rank / 6,
        raw / 3,
        conf / 5,
        gap / 3,
        center / 4,
        (strong - wb) / 6,
        ((strong - second) / 6),
        strong / 5,
        softmax(logits, axis=1),
        softmax(p, axis=1),
        pos / lengths,
        stop / lengths,
        (pos == 0),
        (stop == lengths),
        np.log1p(size) * 0.6,
        size == 1,
        size > 6,
        np.log(lengths / 144.0),
        np.maximum(lengths - 64, 0) / 160,
        np.maximum(lengths - 128, 0) / 160,
        np.log(nquestion / 13.0),
        visible.sum(1, keepdims=True) / 8,
        *(lead == v for v in QUESTION),
        token == 1996,
        token == 1037,
        token == 1997,
        (token >= 1014) & (token <= 1023),
        (token >= 2199) & (token <= 2450),
        (last >= 1014) & (last <= 1023),
        token == last,
    ]
    features = np.stack([np.broadcast_to(z, (n, k)) for z in features], 2)
    if not np.isfinite(features[visible]).all():
        raise ValueError("Invalid observations")
    return np.where(visible[..., None], np.clip(features, -4, 4), 0.0).astype("f"), visible


def fees(lengths, question):
    return np.minimum(
        384, np.minimum(lengths[:, :, None], WIDTHS) + question[:, None, None] + 3
    ).astype("i")


def design(a, depth):
    x, visible = information(a, depth)
    price = fees(a["lengths"], a["question"])
    width = np.minimum(a["lengths"][:, :, None], WIDTHS)
    cov = width / a["lengths"][:, :, None]
    feat = np.stack(
        [
            cov,
            1 - cov,
            (cov >= 1.0),
            price / 175.0,
            np.log(width / 96.0),
            np.maximum(0, (a["lengths"][:, :, None] - width) / 120),
        ],
        axis=-1,
    ).astype("f")
    return x, visible, feat


@dataclass
class Distribution:
    prior: np.ndarray
    cheap: np.ndarray
    positive: np.ndarray
    original: np.ndarray
    revised: np.ndarray
    null: np.ndarray

    @classmethod
    def from_logits(cls, address, success, observed):
        prior = softmax(address.astype("d"), axis=1)[:, :-1]
        q = expit(success.astype("d"))
        yes, no, neg, verify = np.split(observed.astype("d"), 4, axis=-1)
        yes, no, neg = (softmax(x, axis=-1) for x in (yes, no, neg))
        return cls.make(prior, q, yes, no, neg, expit(verify))

    @classmethod
    def make(cls, p, q, yes, no, neg, v):
        # Split F1 into successes and failures of an auxiliary coin.
        original = q[:, :, None, None] * yes
        positive = original + (1.0 - q[:, :, None, None]) * no
        revised = positive * v
        revised[..., 2::3] = original[..., 2::3]
        return cls(p, q, positive, original, revised, neg)

    def verify(self):
        n, k = self.prior.shape

        def finite(x):
            return np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1.0 + 1e-8

        if not (
            finite(self.prior)
            and finite(self.cheap)
            and (self.prior.sum(1) <= 1.0 + 1e-8).all()
            and self.cheap.shape == (n, k)
        ):
            raise ValueError("Invalid address distribution")
        for a in (self.null, self.positive, self.original, self.revised):
            if a.ndim != 4 or a.shape[:2] != (n, k) or a.shape != self.null.shape or not finite(a):
                raise ValueError("Incompatible likelihoods")
        if (
            self.null.min() <= 0
            or (np.maximum(self.original, self.revised) > self.positive + 1e-8).any()
        ):
            raise ValueError("Invalid density")
        for a, v in [
            (self.null, 1.0),
            (self.positive, 1.0),
            (self.original, self.cheap[:, :, None]),
        ]:
            if np.max(np.abs(a.sum(-1) - v)) > 1.0e-7:
                raise ValueError("Conditional mass is inconsistent")
        return self

    def prices(self, bonus=0.0, verified_only=False):
        if not np.isfinite(bonus) or bonus < 0:
            raise ValueError("Check source weight")
        base = self.prior * (self.cheap + bonus)
        a = self.revised if verified_only else np.maximum(self.original, self.revised)
        pay = self.prior[:, :, None, None] * (a + bonus * self.positive) / self.null
        return base, pay

    def decide(self, actions, replies, bonus=0.0, verified_only=False):
        """One present measurement per experiment. Return address and accepted width (zero for fallback)."""
        n, k = self.prior.shape
        tasks = np.asarray(actions)
        observed = np.asarray(replies)
        if (
            tasks.shape != (n, k)
            or tasks.dtype.kind not in "ui"
            or tasks.min() < 0
            or tasks.max() > self.null.shape[2]
            or observed.shape != (n, k)
        ):
            raise ValueError("Wrong offer dimensions")
        base, paid = self.prices(bonus, verified_only)
        a, b = np.nonzero(tasks)
        c, d = tasks[a, b] - 1, observed[a, b]
        if (
            d.dtype.kind not in "iu"
            or (d < 0).any()
            or (d >= self.null.shape[-1]).any()
            or not self.prior[a, b].all()
        ):
            raise ValueError("Missing or forbidden observation")
        base[a, b] = paid[a, b, c, d]
        if verified_only:
            base[(tasks == 0) & tasks.any(1, keepdims=True)] = -np.inf
        pick = np.zeros_like(tasks)
        use = self.revised[a, b, c, d] >= self.original[a, b, c, d]
        pick[a, b] = np.where(use | verified_only, c + 1, 0)
        which = base.argmax(1)
        return which, pick[np.arange(n), which]
