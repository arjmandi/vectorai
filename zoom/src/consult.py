"""A decision to buy a question-passage interaction. No responses or gold labels on disk here."""

from dataclasses import dataclass

import numpy as np

from .selective import prepare, take

DEPTHS = np.array([1, 2, 4, 8])
RATES = np.array(
    [0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.055, 0.075, 0.10, 0.15, 0.24]
)
# 0 is free after retrieving the pointer, 1:5 are full, 5:9 are the reused layers.
ASK = 9
AFTER = np.arange(6)
KINDS = ("large", "direct", "paid", "option", "expected")


def rank(z, penalty=0.5):
    """The last coordinates are a best pair of logits, the null logits and the span gap."""
    return z[..., 3].astype(float) - penalty * z[..., 4].astype(float)


def vote(b, z, weight, penalty):
    """Accept an n x k set of paid observations, ordered by the original ranking."""
    if (
        b.ndim != 2
        or not len(b)
        or z.ndim != 3
        or z.shape[-1] != 6
        or len(b) != len(z)
        or not 1 <= z.shape[1] <= b.shape[1]
        or not np.isfinite(z).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Missing or non-finite observations")
    return (b[:, : z.shape[1]] + weight * rank(z, penalty)).argmax(1)


def amounts(lengths, fraction=0.30):
    """Known prices for buying a prefix once, including all question tokens."""
    if (
        lengths.ndim != 2
        or lengths.shape[1] != 8
        or not np.isfinite(lengths).all()
        or lengths.min() < 1
        or lengths.max() > 384
        or not np.isfinite(fraction)
        or not 0 < fraction <= 1
    ):
        raise ValueError("Expected bounded positive token costs")
    totals = (lengths.cumsum(1)[:, DEPTHS - 1] + 20 * DEPTHS + 16) / 180.0
    return np.column_stack([np.zeros(len(lengths)), totals, fraction * totals])


def additional(cost):
    """Additional charges after acquiring the first observation. Sunk cost is handled outside."""
    extra = cost[:, AFTER].copy()
    extra[:, 5] = 0
    return extra


@dataclass
class Visible:
    order: np.ndarray
    b: np.ndarray
    feature: np.ndarray
    token: np.ndarray
    cost: np.ndarray
    chosen: np.ndarray
    confidence: np.ndarray
    first: np.ndarray

    def append(self, ids, z):
        """One observed span per row. Do not even pass later observations to this function."""
        if z.shape != (len(ids), 6) or not np.isfinite(z).all():
            raise ValueError("One first lookup required per row")
        h = self.first[ids]
        same = z[:, 1:3] == h[:, :2]
        inter = np.maximum(0, np.minimum(z[:, 2], h[:, 1]) - np.maximum(z[:, 1], h[:, 0]))
        union = np.maximum(z[:, 2], h[:, 1]) - np.minimum(z[:, 1], h[:, 0])
        if np.any((z[:, 1] < 0) | (z[:, 2] <= z[:, 1])) or np.min(union) <= 0:
            raise ValueError("Invalid source interval")
        return np.ascontiguousarray(
            np.column_stack(
                [
                    self.feature[ids],
                    z[:, 1:],
                    rank(z),
                    rank(z, 1.0),
                    same,
                    inter / union,
                    z[:, 2] - z[:, 1],
                    np.abs(z[:, 1:3] - h[:, :2]),
                    self.chosen[ids] == 0,
                ]
            ),
            "f",
        )


def visible(p, pointer, length, question, fraction=0.30):
    order, b, point, conf, x = prepare(p, pointer, length, question, dict(k=0, gain=2.0))
    token = take(length, order)
    return Visible(
        order, b, x, token, amounts(token, fraction), point, conf, take(pointer, order)[:, 0]
    )


def after(y, cost, rate):
    """y[:,j] predicts a gain over the pointer, whose incremental value is zero."""
    if len(y) != len(cost) or y.shape[1:] != (5,) or not np.isfinite(y).all() or rate < 0:
        raise ValueError("Bad continuation estimates")
    return np.column_stack([np.zeros(len(y)), y]) - rate * additional(cost)


def before(y, cost, index, mode, value=None):
    """At the first stage see only estimates per request, including an optional continuation."""
    if (
        not 0 <= index < len(RATES)
        or mode not in KINDS
        or len(y) != len(cost)
        or y.shape[1:] != (8,)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Bad entry estimates")
    rate = RATES[index]
    if mode == "paid":
        return np.full(len(y), ASK)
    u = np.column_stack([np.zeros(len(y)), y]) - rate * cost
    if mode == "large":
        return u[:, :5].argmax(1)
    if mode == "direct":
        return u.argmax(1)
    if value is None or value.shape != (len(y),) or not np.isfinite(value).all():
        raise ValueError("Missing estimate of the paid observation")
    return np.column_stack([u, value - rate * cost[:, 5]]).argmax(1)


def payment(initial, final):
    """Resolve the total number of physical calls. The request to observe is never a free call."""
    if (
        initial.shape != final.shape
        or initial.ndim != 1
        or not np.issubdtype(initial.dtype, np.integer)
        or not np.issubdtype(final.dtype, np.integer)
        or np.any((initial < 0) | (initial > ASK) | (final < 0) | (final >= ASK))
        or np.any(np.where(initial == ASK, final > 5, final != initial))
    ):
        raise ValueError("Impossible charge history")
    deep = np.r_[0, DEPTHS, np.zeros(4, int)][final]
    short = np.r_[np.zeros(5, int), DEPTHS, 1][initial]
    return deep, short


def charges(v, initial, final):
    deep, short = payment(initial, final)
    row = np.arange(len(final))
    prefix = np.column_stack([np.zeros(len(v.b), int), v.token.cumsum(1)])
    total = v.cost[row, np.minimum(initial, 8)]
    total = np.where(
        initial == ASK, v.cost[:, 5] + additional(v.cost)[row, np.minimum(final, 5)], total
    )
    return np.column_stack([deep, short, prefix[row, deep], prefix[row, short], total])


def stage0(v, cfg, models):
    mode = cfg["mode"]
    if mode == "fixed":
        return np.full(len(v.b), cfg["id"], int)
    if mode == "threshold":
        if cfg.get("offer", True):
            return np.full(len(v.b), ASK, int)
        return np.where(v.confidence >= cfg["limit"], 0, cfg["id"])
    j = cfg["rate"]
    option = None
    if mode in ("option", "expected"):
        option = models[mode].predict(v.feature, thread_count=1)[:, j]
    y = models["base"].predict(v.feature, thread_count=1)
    return before(y, v.cost, j, mode, option)


def stage1(v, rows, observed, cfg, models):
    """A final decision. Cannot request another paid observation after this one."""
    if observed.shape != (len(rows), 6) or not np.isfinite(observed).all():
        raise ValueError("Unexpected observation count")
    if cfg["mode"] == "threshold":
        return np.where(rank(observed, cfg["null"]) >= cfg["limit"], 5, cfg["id"])
    x = v.append(rows, observed)
    pred = models["after"].predict(x, thread_count=1)
    return after(pred, v.cost[rows], RATES[cfg["rate"]]).argmax(1)


def depth(id):
    if np.any((id < 0) | (id > ASK)):
        raise ValueError("Unknown observation")
    return np.r_[np.zeros(5, int), DEPTHS, 1][id]


def larger(id):
    if np.any((id < 0) | (id >= ASK)):
        raise ValueError("Unresolved action")
    return np.r_[0, DEPTHS, np.zeros(4, int)][id]
