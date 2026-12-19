"""Choose an observed literal quotation, an observed set or a refusal.

Labels live outside Trace. A forecast only takes a Trace constructed under a
specific stopping point. Column 0 is always refusal. The two columns per
paid level contain the best single interval and maximum-weight set.
"""

from dataclasses import dataclass

import numpy as np

from .absence import simple, truth
from .absence_decision import threshold
from .absence_policy import features, together

METHODS = ("early_flow", "mid_flow", "many")
CUES = ("what", "who", "where", "when", "which", "how", "in", "whom", "are", "were", "and", "all")


def matrix(values):
    if not values:
        raise ValueError("Empty history")
    a = np.asarray(values, "f")
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Check features")
    return a


def syntax(q, offer):
    w = q.question.casefold().replace(q.title.casefold(), " XXX ").strip(" ?.").split()
    if not w:
        w = [""]
    s = offer.quote(q.sentence, False)
    b = offer.quote(q.sentence, True)
    a, d = simple(s), simple(b)
    length = max(1, len(q.sentence))
    i, j = offer.best if offer.best else (0, 0)
    return [
        *(w[0] == cue for cue in CUES),
        *(cue in w for cue in CUES),
        w.count("XXX"),
        len(w),
        sum(p.endswith("s") for p in w),
        q.sentence.count(","),
        q.sentence.count(" and "),
        len(a),
        len(d),
        len(a & d),
        len(d - a),
        len(a - d),
        a == d,
        i / length,
        j / length,
        s.isupper(),
        s.isdigit(),
        s[:1].isupper(),
        s[-1:].isupper(),
        len(set(w) & d),
        len(set(w) & a),
        len(d & simple(q.title)),
        len(a & simple(q.title)),
    ]


@dataclass(frozen=True)
class Trace:
    x: np.ndarray
    keys: tuple

    @classmethod
    def from_offers(cls, decision, offers, requests, length):
        if not len(requests) == len(offers) == len(length) or len(requests) == 0:
            raise ValueError("Check aligned offers")
        extra = matrix([syntax(q, o) for q, o in zip(requests, offers, strict=True)])
        x = np.column_stack([features(decision, offers, requests, length), extra])
        keys = tuple(
            tuple(frozenset(simple(o.quote(q.sentence, multi))) for multi in (False, True))
            for q, o in zip(requests, offers, strict=True)
        )
        return cls(x, keys)

    def push(self, step, first, last):
        if len(self.keys) != len(step.keys) or not len(self.keys) == len(first) == len(last):
            raise ValueError("Missing or repeated step")
        prior = together(self.x, step.x, first, last)
        cross = matrix(
            [
                [
                    v
                    for a in hs
                    for b in ht
                    for v in (a == b, len(a & b), len(a ^ b), len(a & b) / max(1, len(a | b)))
                ]
                for hs, ht in zip(self.keys, step.keys, strict=True)
            ]
        )
        return Trace(
            np.column_stack([prior, cross]),
            tuple(a + b for a, b in zip(self.keys, step.keys, strict=True)),
        )

    @property
    def has(self):
        return np.array([[bool(k) for k in row] for row in self.keys])

    def labels(self, gold):
        """Columns are quotations by depth. Empty output never earns positive credit."""
        return np.asarray(
            [
                [int(bool(key) and key == a) for key in row]
                for a, row in zip(gold, self.keys, strict=True)
            ],
            dtype=np.int8,
        )


def tables(gold, trace):
    """Integer contributions for all choices. Includes the refusal decision."""
    y = [truth(a) for a in gold]
    n = len(y)
    real = np.asarray([bool(v) for v in y], "B")
    returned = np.column_stack([np.zeros(n, "B"), trace.has])
    data = np.zeros((*returned.shape, 4), dtype=np.int8)
    data[:, 1:, 0] = trace.labels(y)
    data[..., 1] = (1 - real[:, None]) * (1 - returned)
    data[..., 2] = returned
    data[..., 3] = real[:, None]
    return data


def take(table, choice):
    y = np.asarray(choice)
    if (
        table.ndim < 2
        or y.shape != (len(table),)
        or not np.issubdtype(y.dtype, np.integer)
        or np.any(y < 0)
        or np.any(y >= table.shape[1])
    ):
        raise ValueError("Unavailable choice")
    return table[np.arange(len(y)), y]


@dataclass(frozen=True)
class Bid:
    choice: np.ndarray
    score: np.ndarray

    def apply(self, cut):
        if not np.isfinite(cut):
            raise ValueError("Invalid cutoff")
        return np.where(self.score > cut, self.choice, 0).astype("B")

    def fit(self, data):
        tp, _, pred, real = take(data, self.choice).T
        return threshold(self.score, tp, pred, real)


def propose(probability, eligible, offset=0):
    """Tie priority is single first, then more recent. No quote is an eligible outcome."""
    p = np.asarray(probability)
    e = np.asarray(eligible)
    if (
        p.ndim != 2
        or e.shape != p.shape
        or not p.shape[1]
        or p.shape[1] % 2
        or not np.isfinite(p).all()
        or offset not in (0, 2, 4)
        or offset + p.shape[1] > 6
        or e.dtype != bool
    ):
        raise ValueError("Invalid menu")
    t = np.where(e, np.clip(p, 0, 1), -1.0)
    k = np.arange(p.shape[1] - 2, -1, -2)
    order = np.r_[k, k + 1]
    j = order[np.argmax(t[:, order], axis=1)]
    value = take(t, j)
    return Bid(np.where(value > 0, j + 1 + offset, 0).astype("B"), np.maximum(value, 0))


def utility(data, choice, rho):
    tp, tn, offered, _ = take(data, choice).T.astype(float)
    if not 0 <= rho <= 1:
        raise ValueError("Invalid reference")
    return 2.0 * tp - rho * offered, 1.0 - tp - tn


def reached(choices, level):
    """Realize the indicated stops, checking that every offered answer was visible."""
    level = np.asarray(level)
    c = np.asarray(choices)
    if (
        level.shape != (len(c),)
        or c.shape != (len(c), 3)
        or np.any(level < 1)
        or np.any(level > 3)
        or not np.issubdtype(level.dtype, np.integer)
        or not np.issubdtype(c.dtype, np.integer)
        or np.any(c < 0)
        or np.any(c > [2, 4, 6])
    ):
        raise ValueError("Lookahead or missing stage")
    return take(c, level - 1)


def ideal(data, lengths, fraction, observed=None, *, newest=False, single=False):
    """Perfect references. Return the best possible count of exact positives in one batch.

    Each additional correct quotation is worth one. Charging the first
    stage even to the oracle is essential. Return the actual depths too.
    """
    from .absence_cap import extra, weights

    cost = weights(lengths)
    n = len(cost)
    if data.shape != (n, 7, 4):
        raise ValueError("Need every quote")
    correct = data[:, 1:, 0].astype(bool)
    if single:
        correct[:, 1::2] = False
    if observed is not None:
        level = np.asarray(observed)
        if (
            level.shape != (n,)
            or not np.issubdtype(level.dtype, np.integer)
            or np.any((level < 1) | (level > 3))
        ):
            raise ValueError("Invalid observed schedule")
        stage = np.repeat([1, 2, 3], 2)[None]
        valid = stage == level[:, None] if newest else stage <= level[:, None]
        if np.dot(level - 1, cost) > extra(cost, fraction):
            raise ValueError("Infeasible schedule")
        return (correct & valid).any(axis=1), level
    if newest:
        raise ValueError("Newest is a sensitivity for frozen schedules only")
    earliest = correct.reshape(n, 3, 2).any(axis=2)
    reach = earliest.any(axis=1)
    more = earliest.argmax(axis=1)
    fee = more * cost
    ids = np.flatnonzero(reach)
    j = ids[np.argsort(fee[ids], kind="stable")]
    hit = np.zeros(n, bool)
    hit[j[np.cumsum(fee[j]) <= extra(cost, fraction)]] = True
    return hit, 1 + more * hit
