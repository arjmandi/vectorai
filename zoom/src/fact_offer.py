"""Allocate a second article reader. All inputs precede that reader's call."""

from dataclasses import dataclass
from math import exp, prod

import numpy as np

from .fact_codec import RELATIONS
from .fact_spans import END, FIRST, LAST, LOG, MASS_A, MASS_B, PEAK, SIZE, START, weights


@dataclass(frozen=True)
class Offer:
    price: int
    rank: float
    known: bool
    features: tuple


def proposal(location, stored, history, terms):
    article = location.article
    lines = article.lines
    raw = location.scores
    x = raw[raw[:, SIZE] > 0]
    r = article.role
    cost = len(location.source.ids)
    prediction = location.top("peak")
    prob = 0.0
    if prediction is None:
        cues = [0.0] * 33
    else:
        j, a, b, v = prediction
        scores = x[:, PEAK]
        z = float(np.logaddexp.reduce(x[:, LOG]))
        best = float(scores.max())
        runner = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else best - 80.0
        mass = weights(x[:, LOG])
        prob = min(1.0, exp(best - z))
        p = raw[j]
        vals = terms.get(r, {})
        src = lines[j]
        cues = [
            j,
            len(src),
            len(v),
            a,
            b - a,
            len(src) - b,
            int(v[0].isupper()),
            int(v[0].isdigit()),
            int(v[-1].isdigit()),
            int(v[-1].isalpha()),
            vals.get(v.strip().lower(), 0),
            int(v.lower() in article.name.lower()),
            p[END] - p[START] + 1,
            p[START],
            p[END],
            best,
            z,
            best - z,
            best - runner,
            prob,
            p[LOG] - best,
            p[LOG] - z,
            mass.max(),
            (mass * mass).sum(),
            p[FIRST],
            p[LAST],
            p[MASS_A],
            p[MASS_B],
            float(x[:, FIRST].max()) - float(p[FIRST]),
            float(x[:, LAST].max()) - float(p[LAST]),
            float(x[:, LOG].max()) - float(p[LOG]),
            float((scores > best - 4.0).sum()),
            int(bool(stored) and stored[:3] == prediction[:3]),
        ]
    fixed = (
        cost,
        len(lines),
        len(x),
        int(cost >= 512),
        RELATIONS.index(r),
        int(stored is not None),
        int(article.named),
        len(article.related),
        article.frequency,
        article.ambiguity,
        article.count,
        len(history.tags(article.name)),
        len(history.targets(article.name, r)),
        int(article.name in history.answers),
        sum(word.count("(") for word in lines),
    )
    return Offer(cost, prob, stored is not None, tuple(map(float, (*fixed, *cues))))


@dataclass(frozen=True)
class Ticket:
    price: int
    prob: float
    known: bool
    good: float
    gain: float
    loss: float

    @property
    def final(self):
        return min(1.0, max(0.0, self.good + self.gain - self.loss))


def predict(models, groups):
    """Fixed order, one CPU batch, one ticket per article. Group by question after scoring."""
    flat = [a for group in groups for a in group]
    if not flat:
        return [[] for group in groups]
    features = np.asarray([u.features for u in flat], dtype="f", order="F")
    values = np.stack([m.predict_proba(features, thread_count=2)[:, 1] for m in models], 1)
    if values.shape != (len(flat), 3):
        raise ValueError("Check number of scoring models")
    out = []
    k = 0
    for group in groups:
        out.append(
            tuple(
                Ticket(u.price, u.rank, u.known, *map(float, v))
                for u, v in zip(group, values[k : k + len(group)], strict=True)
            )
        )
        k += len(group)
    return out


def subsets(tickets):
    if not 1 <= len(tickets) <= 8:
        raise ValueError("Exhaustive control supports one to eight articles")
    allowed = sum(1 << i for i, t in enumerate(tickets) if not t.known)
    return tuple(s for s in range(1 << len(tickets)) if s & allowed == s)


def objective(tickets, subset, method):
    old = prod(t.good for t in tickets)
    if method == "joint":
        return prod(t.final if subset >> i & 1 else t.good for i, t in enumerate(tickets)) - old
    if method not in ("mass", "risk", "gain", "repairs", "confidence"):
        raise ValueError(method)
    total = 0.0
    for i, t in enumerate(tickets):
        if subset >> i & 1:
            if method in ("mass", "confidence"):
                total += 1 - t.prob
            elif method == "risk":
                total += 1 - t.good
            elif method == "gain":
                total += t.gain - t.loss
            else:
                total += t.gain
    return total


def cost(tickets, subset):
    return sum(t.price for i, t in enumerate(tickets) if subset >> i & 1)


def charge(tickets, method, fee):
    """The confidence comparator ignores length when purchasing, but pays its actual length."""
    if not 0 <= fee < float("inf"):
        raise ValueError("Check price")
    active = subsets(tickets)
    if method == "none":
        return 0
    if method == "all":
        return active[-1]
    if method != "joint":
        return sum(
            1 << i
            for i, t in enumerate(tickets)
            if not t.known
            and objective((t,), 1, method) > fee * (1 if method == "confidence" else t.price)
        )
    return max(
        active,
        key=lambda s: (
            objective(tickets, s, method) - fee * cost(tickets, s),
            -cost(tickets, s),
            -s,
        ),
    )
