"""Choose a width and a depth policy from cheap information only."""

import numpy as np
from scipy.special import softmax

from .pointer import votes
from .selective import ACTIONS, proposed, take

WIDTHS = ("w64", "w96", "w128", "short", "careful", "full")
BASE = [("pointer", "preview")] + [(k, action) for k in WIDTHS for action in ACTIONS[1:]]
BUDGET = np.array([64, 96, 128, 80, 120, 384])
MANDATORY = np.array([1, 2, 4, 8, 1, 1, 1, 1, 1])


def indicators(prior, head, question, length, extra=None):
    """The actual responses of any paid reader are deliberately absent."""
    p = np.asarray(prior, "d")
    a = np.asarray(head, "d")
    q, d = np.asarray(question, int), np.asarray(length, int)
    n = len(q)
    if (
        p.shape != (n, 8)
        or a.shape != (n, 8, 6)
        or d.shape != p.shape
        or q.shape != (n,)
        or not n
        or q.min() < 1
        or q.max() > 380
        or d.min() < 1
        or not np.isfinite(p).all()
        or not np.isfinite(a).all()
        or np.any(a[:, :, 0] < 0)
        or np.any(a[:, :, 1] > d)
        or np.any(a[:, :, 1] <= a[:, :, 0])
    ):
        raise ValueError("Malformed question or address features")
    order, b = proposed(p, a, gain=2.0)
    z = take(a, order)
    dl = take(d, order)
    first, conf = votes(p, a, 2, 0.15)
    shape = np.minimum(384, dl + q[:, None] + 3)
    weights = softmax(b, axis=1)
    gaps = b[:, :1] - b
    size = z[:, :, 1] - z[:, :, 0]
    cols = [
        q,
        first,
        conf,
        order[:, :3],
        take(p, order)[:, :3],
        b[:, :3],
        gaps[:, 1:5],
        shape[:, :4],
        size[:, :3],
        (z[:, :3, 0] + z[:, :3, 1]) / (2 * dl[:, :3]),
        z[:, :3, 2:].reshape(n, -1),
        z[:, 0, 2:] - z[:, 1, 2:],
        z.std(1),
        (weights * gaps).sum(1),
        (weights * size).sum(1),
        (weights * shape).sum(1),
        (first == order[:, 0]),
        (z[:, 0, 0] == 0),
        (z[:, 0, 1] == dl[:, 0]),
    ]
    if extra is not None:
        if np.shape(extra) != a.shape or not np.isfinite(extra).all():
            raise ValueError("Malformed second predictor")
        k, aux = votes(p, extra, 1.5, 1.0)
        h = take(np.asarray(extra), order)
        overlap = np.maximum(
            0, np.minimum(h[:, :, 1], z[:, :, 1]) - np.maximum(h[:, :, 0], z[:, :, 0])
        )
        union = np.maximum(h[:, :, 1], z[:, :, 1]) - np.minimum(h[:, :, 0], z[:, :, 0])
        ratio = overlap / np.maximum(union, 1)
        cols.extend(
            [
                k,
                aux,
                k == first,
                h[:, :3].reshape(n, -1),
                ratio[:, :3],
                (ratio * weights).sum(1),
                (z[:, :3, :2] == h[:, :3, :2]).reshape(n, -1),
                np.abs(h[:, 0] - z[:, 0]),
                conf - aux,
            ]
        )
    # All optional widths are functions of the cheap data. Predict length deviations for
    # shortest-credible-interval crops. Do not fetch or crop documents to price them here.
    visible = np.minimum(shape[:, None, :], BUDGET[None, :, None] + q[:, None, None] + 3)
    fixed = (visible + 20).cumsum(axis=2)[:, :, MANDATORY - 1] + 16
    cost = np.column_stack([np.zeros(n), fixed.reshape(n, -1)])
    return np.ascontiguousarray(np.column_stack(cols), "f"), cost, first, conf[:, 0], order, b


def changes(outcome, cost):
    """Encode action effects relative to accepting the pointer immediately."""
    if outcome.shape != (*cost.shape, 7) or not np.isfinite(outcome).all():
        raise ValueError("Invalid training outcomes")
    difference = outcome[:, 1:, 1:3] - outcome[:, :1, 1:3]
    extra = (outcome[:, 1:, -1] - cost[:, 1:]) / 175
    return np.concatenate([difference, 0.15 * extra[:, :, None]], axis=2).reshape(len(cost), -1)


def forecasts(prediction, cost):
    """Predicted reward differences and expected expenditure. Column zero is the skip action."""
    if (
        cost.ndim != 2
        or cost.shape[1] != len(BASE)
        or np.any(cost < 0)
        or prediction.shape != (len(cost), 3 * (len(BASE) - 1))
        or not np.isfinite(prediction).all()
        or not np.isfinite(cost).all()
    ):
        raise ValueError("Incompatible costs and value estimates")
    n = len(cost)
    est = prediction.reshape(n, -1, 3)
    expected = cost[:, 1:] + (175 / 0.15) * est[:, :, 2]
    floor = np.ones(len(BASE) - 1)
    uncertain = np.repeat(np.array([False, False, False, True, True, False]), len(ACTIONS) - 1)
    floor[uncertain] = 0.4
    expected = np.minimum(8 * 404 + 16, np.maximum(cost[:, 1:] * floor, expected))
    result = np.zeros((n, len(BASE), 3))
    result[:, 1:, :2] = np.clip(est[:, :, :2], -1, 1)
    result[:, 1:, 2] = expected / 175
    return result


def eligible(group):
    if group == "all":
        return np.ones(len(BASE), bool)
    if group == "direct":
        return np.array([not a.startswith("two") for _, a in BASE])
    if group == "fixed":
        return np.array([a.startswith("fixed") or a == "preview" for _, a in BASE])
    if group == "full":
        return np.array([w in ("pointer", "full") for w, _ in BASE])
    if group == "no_skip":
        return np.arange(len(BASE)) > 0
    raise ValueError("Unknown group")


def route(est, group, weight, price):
    if (
        est.ndim != 3
        or est.shape[1:] != (len(BASE), 3)
        or not np.isfinite(est).all()
        or not (0 <= weight < np.inf and 0 <= price < np.inf)
    ):
        raise ValueError("Invalid policy")
    expected = est[:, :, 0] + weight * est[:, :, 1] - price * est[:, :, 2]
    expected[:, ~eligible(group)] = -np.inf
    return expected.argmax(1)
