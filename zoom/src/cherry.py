"""Single-address observations for answering and for deciding whether to pay."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .data import CACHE
from .guten import check
from .lychee import FLOOR
from .mango import DECODERS
from .nectarine import PROPOSALS, SIGNALS, distances
from .pansy import PRODUCT, SLOTS
from .pansy_fit import calibrate

NAMES = ("full", "local", "positions", "numeric", "product", "address", "locator", "original")
COLUMNS = (
    np.arange(87),
    np.r_[0:16, 17:81],
    np.r_[0:7, 17:81],
    np.arange(17, 81),
    np.r_[17:29, 41:47, 59:80],
    np.r_[17:27, 59:80],
    np.arange(17, 27),
    np.array([], int),
)
DEFER = ("address", "locator")
HOME = CACHE / "cherry"
SCALE = 1.5
BUDGET = (960, 1280, 1472, 1504, 1535, 1664, 1775)
MAIN = "local"


def compact(base):
    check(base.ndim == 2 and base.shape[1] == 8 and np.isfinite(base).all())
    return base.argmax(1)


def bid(x):
    return SCALE * np.maximum(FLOOR, 1 - x)


def statistics(stream, leader):
    top = stream[np.arange(len(leader)), leader]
    s = np.sort(stream, axis=1)
    return np.column_stack(
        [
            top,
            stream.sum(1),
            s[:, -1],
            s[:, -2],
            s[:, -1] - s[:, -2],
            top - s[:, -1],
            (stream**2).sum(1),
        ]
    )


def basic(y, order, base, rich, weak):
    j = compact(base)
    i = np.arange(len(j))
    rank = np.argsort(order, axis=1)[i, j]
    prefix = np.column_stack(
        [
            y["prior"][i, j],
            y["prior"][:, 0],
            y["head"][i, j, 2:],
            j,
            rank,
            y["question"],
            y["lengths"][i, j],
        ]
    )
    suffix = np.column_stack([statistics(p, j) for p in (base, rich, weak)])
    check(prefix.shape == (len(j), 10) and suffix.shape == (len(j), 21))
    return prefix, suffix


def local(front, choices, utility, strings):
    """The arrays carry only one compact candidate per question."""
    prefix, suffix = front
    n = len(prefix)
    check(choices.shape == (n, len(DECODERS), 8) and utility.shape == (n,))
    own = choices[:, PRODUCT]
    risk = 1 - np.column_stack(
        [own[:, 5:7].min(1), own[:, 5:7].mean(1), own[:, 7], own[:, 2:4].min(1)]
    )
    dist = np.zeros((n, len(PROPOSALS), 4))
    for i in range(n):
        tokens = strings(i, PRODUCT)
        if not tokens:
            risk[i] = 1.0
        for h, text in enumerate(PROPOSALS):
            k = DECODERS.index(text)
            dist[i, h] = distances(tokens, strings(i, k), own[i, :2], choices[i, k, :2])
    check(len(SIGNALS) == 13)
    disagreement = np.column_stack(
        [dist[:, :k, t // 3].mean(1) for t, (_, k) in enumerate(SIGNALS[:-1])]
    )
    x = np.column_stack(
        [
            risk,
            disagreement,
            prefix,
            own[:, 1] - own[:, 0],
            own[:, 0] / prefix[:, -1],
            choices[:, SLOTS, 2:].reshape(n, -1),
            suffix,
            utility.astype(float),
        ]
    )
    check(x.shape == (n, 80) and np.isfinite(x).all())
    return x


@dataclass
class Calibration:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray

    @classmethod
    def fit(cls, x, y):
        center = np.mean(x, axis=0)
        raw = np.std(x, axis=0)
        spread = np.where(raw > 1e-8, raw, 1.0)
        z = np.clip((x - center) / spread, -5, 5)
        b, report = calibrate(z, y, np.zeros(len(y)))
        return cls(center, spread, b), report

    def apply(self, x):
        check(x.shape[1:] == self.center.shape and np.isfinite(x).all())
        z = np.clip((x - self.center) / self.scale, -5, 5)
        return expit(self.beta[0] + z @ self.beta[1:])


def select(d, base, rich, weak, order, documents, tokenize):
    leader = compact(base)
    i = np.arange(len(leader))
    chosen = np.stack((i, leader), axis=1)
    y = dict(question=d["question"], prior=d["prior"], lengths=d["lengths"], head=d["locator"])
    front = basic(y, order, base, rich, weak)
    v = d["choices"][0, i, leader]
    text = d["ids"][i, leader]
    start = d["dp"][text]

    def words(j, k):
        a, b = v[j, k, :2].astype(int)
        left = d["span"][start[j] + a, 0]
        right = d["span"][start[j] + b - 1, 1]
        return tuple(tokenize(documents[text[j]][left:right]))

    x = local(front, v, d["scores"][0, i, leader], words)
    return chosen, x


def terminal(p, posterior, premium, visible, incumbent, peak, valid, cheap, nonempty):
    """Implement MINT 914 including normalization and tie rules. Hidden cells can be NaN."""
    n = len(p)
    lead = p.argmax(1)
    i = np.arange(n)
    check(
        visible.shape
        == p.shape
        == posterior.shape
        == premium.shape
        == peak.shape
        == valid.shape
        == (n, 8)
    )
    check((p > 0).all() and (p < 1).all() and np.all(premium >= 1))
    seen = visible[i, lead]
    paid = visible.any(1)
    check(incumbent.shape == (n,) and np.all((0 <= incumbent) & (incumbent < 8)))
    check((~paid | visible[i, incumbent]).all())
    q = np.where(visible, posterior, 0.5)
    check(((q > 0) & (q < 1)).all())
    old = np.log(p)
    a = premium * np.where(visible, np.exp(old + (logit(q) - logit(p))), p)
    credit = a * np.where(visible, peak, 0.0) * np.where(visible, valid, False)
    bound = a[i, lead]
    score = np.where(visible, credit + 0.5 * a, -np.inf)
    answer = np.where(
        seen,
        -np.inf,
        bound * np.where(seen, 0.0, cheap) * np.where(seen, False, nonempty) + 0.5 * bound,
    )
    left = score.argmax(1)
    best = np.where(score[i, left] >= answer, left, 8)
    keep = paid & (score[i, incumbent] >= np.maximum(score[i, left], answer))
    result = np.where(keep, incumbent, best)
    check((~seen | (result != 8)).all())
    return result
