"""Price a decision made before the value of the next stopping point becomes visible."""

from dataclasses import dataclass

import numpy as np

KNOTS = np.array(
    [-2.0, -1.0, -0.6, -0.3, -0.15, -0.075, -0.03, 0.0, 0.03, 0.075, 0.15, 0.3, 0.6, 1.0, 2.0]
)
BUDGETS = (400, 500, 625, 750, 875, 1000)
WAYS = ("option", "raw", "average", "myopic", "direct", "middle", "confidence", "risk")
NO = 1e15


def project(y, knots=KNOTS):
    """Split mass between adjacent knots so the expectation is unchanged."""
    x = np.asarray(y, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(x < knots[0]) or np.any(x > knots[-1]):
        raise ValueError("Check support")
    if len(knots) < 2 or np.any(np.diff(knots) <= 0):
        raise ValueError("Check knot order")
    r = np.clip(np.searchsorted(knots, x), 1, len(knots) - 1)
    w = (x - knots[r - 1]) / (knots[r] - knots[r - 1])
    out = np.zeros((len(y), len(knots)))
    idx = np.arange(len(y))
    out[idx, r] = w
    out[idx, r - 1] = 1 - w
    return out


def masses(x):
    y = np.maximum(np.asarray(x, float), 0)
    if y.ndim != 2 or not np.isfinite(y).all() or y.shape[1] != len(KNOTS):
        raise ValueError("Check forecast")
    y[y.sum(1) == 0, len(KNOTS) // 2] = 1.0
    return y / y.sum(1, keepdims=True)


def boundary(gain, prob, knots):
    """Break-even additional price in utility units, before division by length."""
    w = np.asarray(prob, dtype=float)
    a = np.asarray(gain, dtype=float)
    b = np.broadcast_to(knots, w.shape)
    if (
        w.ndim != 2
        or a.shape != (len(w),)
        or np.any(w < 0)
        or not np.allclose(w.sum(1), 1)
        or np.any(np.diff(b, axis=1) < 0)
    ):
        raise ValueError("Check conditional law")
    den = 1.0 + np.cumsum(w[:, ::-1], axis=1)
    gains = a[:, None] + np.cumsum((w * b)[:, ::-1], axis=1)
    return np.maximum(a, (gains / den).max(axis=1))


def forecast(first, method):
    a = first[:, 0].clip(-2, 2)
    c = first[:, 1].clip(-2, 2)
    if method == "direct":
        return c / 2
    if method == "average":
        return np.maximum(a, c / 2)
    if method == "myopic":
        return a
    if method in ("option", "raw"):
        w = masses(first[:, 3:])
        law = KNOTS[None, :]
        if method == "option":
            law = law + (c - a - w @ KNOTS)[:, None]
        return boundary(a, w, law)
    raise ValueError(method)


def doubts(margin):
    # A monotone confidence heuristic. It is not a calibrated probability.
    return 1 / (1 + np.exp(np.clip(np.abs(margin), 0, 30)))


def stage_one(first, margin, method, w):
    if method == "middle":
        return np.full(len(w), NO)
    if method == "confidence":
        score = doubts(margin)
    elif method == "risk":
        score = first[:, 2].clip(0, 1)
    else:
        score = forecast(first, method)
    return score / w


def stage_two(second, margin, method, w):
    if method == "direct":
        return np.full(len(w), NO)
    if method == "confidence":
        score = doubts(margin)
    elif method == "risk":
        score = second[:, 1].clip(0, 1)
    elif method in WAYS:
        score = second[:, 0].clip(-2, 2)
    else:
        raise ValueError(method)
    return score / w


def tariff(first, second, cost, budget):
    """A price on the two potential steps, each priced in proportion to input length."""
    cost = np.asarray(cost, np.int64)
    if (
        not first.shape == second.shape == cost.shape
        or first.ndim != 1
        or not len(cost)
        or np.any(cost <= 0)
    ):
        raise ValueError("Invalid input lengths")
    if not 333 <= budget <= 1000 or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Check costs")
    cutoffs = np.concatenate([first, np.minimum(first, second)])
    order = np.argsort(-cutoffs, kind="stable")
    repeated = np.tile(cost, 2)
    ranked = cutoffs[order]
    shared = int(cost.sum())
    limit = 3 * shared * budget // 1000
    stops = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(order) - 1]
    paid = np.cumsum(repeated[order]) + shared
    j = int(np.searchsorted(paid[stops], limit, side="right"))
    cut = (
        float(ranked[stops[j - 1] + 1])
        if 0 < j < len(stops)
        else -NO
        if j == len(stops)
        else float(ranked[0])
    )
    applied = depth(first, second, cut)
    actual = int((applied * cost).sum())
    if actual > limit or (np.any(first == NO) and np.any(applied < 2)):
        raise ValueError("Target infeasible")
    return cut, actual, 3 * shared


def depth(first, second, price):
    left = first > price
    return 1 + left.astype(np.int32) + (left & (second > price)).astype(np.int32)


@dataclass
class Gate:
    first: object
    second: object
    skip: object

    @staticmethod
    def prediction(model, x):
        return np.asarray(model.predict(x, thread_count=1), float)

    def cutoffs(self, x, y, both, length):
        w = np.asarray(length, float) / 64.0
        if np.any(w <= 0):
            raise ValueError("Check question costs")
        a = self.prediction(self.first, x)
        b = self.prediction(self.second, both)
        c = self.prediction(self.skip, y)
        return {
            k: (stage_one(a, x[:, 0], k, w), stage_two(c if k == "middle" else b, y[:, 0], k, w))
            for k in WAYS
        }


def features(decision, offers, requests, length):
    data = []
    for o, q, n in zip(offers, requests, length, strict=True):
        s = o.scores
        best = o.quote(q.sentence, False)
        answer = o.quote(q.sentence, decision.many)
        val = s[0] - decision.cut
        w = answer.casefold()
        name = q.title.casefold()
        question = q.question.casefold()
        data.append(
            [
                val,
                s[0],
                s[1],
                s[0] - s[1],
                s[0] - s[9],
                s[0] - s[2],
                s[4] - s[3],
                s[5] + s[6] - s[9],
                *s[2:],
                abs(val),
                int(val > 0),
                n,
                len(best),
                len(answer),
                len(answer.split()),
                len(o.multiple),
                int(best == answer),
                int(w in question),
                int(w in name),
                int(name in w),
                int(answer.isupper()),
                int(answer.isdigit()),
                int(answer[:1].isupper()),
                len(q.title),
                len(q.sentence),
                len(q.question),
                len(q.question.split()),
                len(set(w.split()) & set(question.split())),
                sum(c.isdigit() for c in answer),
                q.sentence.count(answer),
            ]
        )
    # The extremes are only sentinels. They give no further ranking information.
    return np.clip(np.asarray(data, "f"), -1000, 1000)


def together(x, y, early, mid):
    change = [
        [
            int(a.best == b.best),
            int(a.spans() == b.spans()),
            int(bool(set(a.spans()) & set(b.spans()))),
        ]
        for a, b in zip(early, mid, strict=True)
    ]
    return np.column_stack([x, y, y[:, :9] - x[:, :9], np.asarray(change, "f")])
