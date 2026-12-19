"""Causal trajectories for price prediction. No unpurchased teacher input."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .audit_policy import candidate, initial, strength
from .audit_run import panels
from .opportunity import information
from .rank_forecast import opening


@dataclass
class Walk:
    order: np.ndarray
    offer: np.ndarray
    x: np.ndarray
    choice: np.ndarray
    mask: np.ndarray
    counts: list


def state(a, x, q, paid, answer, score, first, winner, next_, wave, priority):
    """Information available just before paying for the new site."""
    i = np.arange(len(q))
    h = winner
    u = next_
    p = a["prior"]
    y = score[i, h]
    top = q[i, u]
    last = answer[i, h]
    z = answer[i, first]
    left, right, peak, null, gap = last.T
    retain = a["starts"][i, h]
    end = a["ends"][i, h]
    overlap = np.maximum(0, np.minimum(end, right) - np.maximum(retain, left))
    used = paid.sum(1)
    left_count = (~paid).sum(1)

    def maximum(array, mask):
        return np.where(mask, array, -np.inf).max(1)

    def min_(array, mask):
        return -maximum(-array, mask)

    def mean(array, mask):
        return (array * mask).sum(1) / mask.sum(1)

    def match(key):
        return a[key][i, h] == a[key][i, u]

    assert np.all(used == wave) and left_count.min() > 0 and not paid[i, u].any()
    # Next cheap, best paid, offered priority and wave occupy the first four fields.
    extra = [
        top,
        y,
        priority[i, u],
        used,
        y - top,
        y - p[i, u],
        top - q[i, h],
        p[i, h] - p[i, u],
        q[i, first] - top,
        q[i, h],
        p[i, h],
        p[i, u],
        q[i, first],
        p[i, first],
        first,
        h,
        u,
        first == h,
        match("initial"),
        match("last"),
        peak,
        null,
        gap,
        peak - 0.5 * null,
        left == retain,
        right == end,
        right - left,
        overlap / np.maximum(np.maximum(right, end) - np.minimum(left, retain), 1),
        score[i, first],
        y - score[i, first],
        z[:, 2],
        z[:, 3],
        z[:, 4],
        a["lengths"][i, u] / a["lengths"][i, h],
        maximum(q, ~paid),
        maximum(p, ~paid),
        maximum(q, ~paid) - y,
        mean(q, ~paid),
        min_(q, ~paid),
        mean(p, ~paid),
        mean(score, paid),
        min_(score, paid),
        (np.where(paid, score, -np.inf) > y[:, None] - 3).sum(1),
        (paid & (a["initial"] == a["initial"][i, h, None])).sum(1),
        ((~paid) & (a["initial"] == a["initial"][i, h, None])).sum(1),
    ]
    for v in (score - q, score - p, answer[:, :, 2], answer[:, :, 3], answer[:, :, 4]):
        extra.extend((min_(v, paid), maximum(v, paid), mean(v, paid)))
    return np.ascontiguousarray(np.column_stack([*extra, x[i, u], x[i, h]]), dtype="f")


def walk(a, buy, model=None, decide=None):
    """Execute local orders. Decide sees current states, global row numbers and local depth."""
    q = initial(a)
    n, m = q.shape
    x, _ = information(a, m)
    first = opening(a)[:, 0]
    active = np.arange(n)
    order = np.full((n, m), -1, "i")
    offers = np.zeros((n, m), "d")
    paid = np.zeros((n, m), bool)
    responses = np.zeros((n, m, 5), "f")
    score = np.zeros((n, m), "d")
    values = np.full((n, m), np.inf)
    winner = np.full(n, -1, "i")
    counts = []
    inputs = None
    t = first
    for wave in range(m):
        assert not paid[active, t].any()
        response = buy(active, t)
        if (
            response.shape != (len(active), 5)
            or response.dtype != np.float32
            or not np.isfinite(response).all()
        ):
            raise ValueError("Check response")
        responses[active, t] = response
        score[active, t] = strength(a["prior"][active, t], response)
        order[active, wave] = t
        paid[active, t] = True
        counts.append(len(t))
        best = np.where(paid[active], score[active], -np.inf).argmax(1)
        updated = active[winner[active] != best]
        winner[active] = best
        if wave == m - 1:
            break
        if model is not None:
            if len(updated):
                v = candidate(
                    panels(a, updated), winner[updated], responses[updated, winner[updated]], model
                )
                values[updated] = np.minimum(values[updated], v)
        elif wave == 0:
            values = q.astype("d")
        t = np.where(paid[active], -np.inf, values[active]).argmax(1)
        offers[active, wave + 1] = values[active, t]
        f = state(
            panels(a, active),
            x[active],
            q[active],
            paid[active],
            responses[active],
            score[active],
            first[active],
            winner[active],
            t,
            wave + 1,
            values[active],
        )
        if inputs is None:
            inputs = np.zeros((n, m - 1, f.shape[1]), "f")
        if not np.isfinite(f).all():
            raise ArithmeticError("Nonfinite state")
        inputs[active, wave] = f
        if decide is not None:
            keep = decide(f, active, wave + 1)
            if keep.shape != active.shape or keep.dtype != bool:
                raise ValueError("Check decision array")
            active = active[keep]
            t = t[keep]
            if not len(active):
                break
    return Walk(order, offers, inputs, winner, paid, counts)


def response(order, needed):
    # A target is delivered on the last required purchase. There may be no
    # optional target if the opener alone already sufficed.
    n, m = order.shape
    h = np.take_along_axis(needed, order, axis=1)
    where = np.where(h, np.arange(m), -1).max(1)
    if np.any(where < 0):
        raise ValueError("Empty offer")
    k = np.arange(1, m)
    next_ = (where[:, None] == k).astype("f")
    need = (where[:, None] >= k).astype("f")
    return dict(
        next=next_,
        need=need,
        average=need / (m - k[None, :]).astype("f"),
        clairvoyant=need / np.maximum(1, where[:, None]).astype("f"),
    )


def heuristics(x):
    q = x[..., 0].astype("d")
    y = x[..., 1]
    result = {f"gap_{gamma:g}": expit(q - gamma * y) for gamma in (0.25, 0.5, 1.0)}
    result["best"] = expit(-0.5 * y)
    result["bare"] = expit(q - x[..., 12])
    return result
