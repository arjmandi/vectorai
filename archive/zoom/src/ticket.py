"""Calibrate any-wrong entry across an arbitrary sequence of early predictions."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import binom

from .duet import Rule, resolve
from .inspection_pairs import validate


def mistake_scores(entry, wrong):
    a = np.asarray(entry, float)
    w = np.asarray(wrong)
    if a.ndim != 2 or not a.size or w.shape != a.shape or w.dtype.kind != "b":
        raise ValueError("Need one entry for each possible error")
    if np.isnan(a).any() or np.isneginf(a).any():
        raise ValueError("Invalid activation")
    return np.where(w, a, np.inf).min(axis=1)


@dataclass(frozen=True)
class Limit:
    threshold: float
    index: int
    marginal: float
    tail: float


def calibrate(scores, allowance, delta=None):
    """Use strict open thresholds. The zero-th order statistic disables all exits."""
    s = np.asarray(scores, float)
    if s.ndim != 1 or not s.size or np.isnan(s).any() or np.isneginf(s).any():
        raise ValueError("Need a vector of calibration scores")
    if not 0 <= allowance < 1 or (delta is not None and not 0 < delta < 1):
        raise ValueError("Invalid error allowance or confidence")
    n = len(s)
    k = int(np.floor((n + 1) * allowance))
    if delta is not None:
        # Keep the marginal bound even if the user requests weak confidence.
        k = min(k, int(binom.ppf(delta, n, allowance)))
        while k > 0 and binom.cdf(k - 1, n, allowance) > delta:
            k -= 1
        while k < n and (k + 1) / (n + 1) <= allowance and binom.cdf(k, n, allowance) <= delta:
            k += 1
    t = float(np.partition(s, k - 1)[k - 1]) if k else -np.inf
    return Limit(t, k, k / (n + 1), float(binom.cdf(k - 1, n, allowance)))


def signals(prior, width, tiny=None):
    """Predictor features. Includes the proposed index and a margin control."""
    if np.asarray(prior).ndim != 2 or np.shape(prior)[1] != 4:
        raise ValueError("Need four padded score columns")
    base = validate(prior, width)
    n = len(base)
    valid = np.isfinite(base)
    if (base[:, 1:] > base[:, :-1]).any():
        raise ValueError("Prior must follow proposal order")
    p = np.where(valid, base, -32.0)
    trend = [p, p[:, :1] - p[:, 1:]]
    active = p.copy()
    if tiny is not None:
        a = np.asarray(tiny, float)
        if a.shape != base.shape or not np.isfinite(a[valid]).all():
            raise ValueError("Missing active reader outputs")
        a = np.where(valid, a, 0)
        active = p + a
        trend.extend([a, active, a[:, :1] - a[:, 1:]])
    rows = np.arange(n)
    order = np.argsort(-np.where(valid, active, -np.inf), axis=1, kind="stable")
    pick = order[:, 0]
    score = np.take_along_axis(active, order, axis=1)
    gap = score[:, 0] - score[:, 1]
    if tiny is not None:
        trend.extend(
            [
                score,
                score[:, :1] - score[:, 1:],
                pick,
                p[rows, pick],
                a[rows, pick],
                a[rows, pick] - a[rows, order[:, 1]],
                p[rows, pick] - p[rows, order[:, 1]],
            ]
        )
    x = np.column_stack(trend)
    if not np.isfinite(x).all():
        raise ValueError("Invalid score magnitudes")
    return pick, gap, x


@dataclass(frozen=True)
class Screen:
    family: str
    threshold: float
    downstream: str = "joint"

    def __post_init__(self):
        if self.family not in {"gate", "equal", "first", "second", "gap"} or np.isnan(
            self.threshold
        ):
            raise ValueError("Unknown screen or invalid threshold")
        if self.downstream not in {"joint", "beam1", "beam2"}:
            raise ValueError("Unknown fallback")


def proposal(family, models, prior, width, tiny=None):
    """Score one exit without any observations from subsequent exits."""
    i = int(tiny is not None)
    offer, gap, x = signals(prior, width, tiny)
    if (family == "first" and i) or (family == "second" and not i):
        return offer, np.full(len(offer), np.inf)
    if family == "gap":
        # The two logit ranges differ. A single uniform scale is a useful control.
        score = expit(-gap / (2 if i else 1))
    else:
        score = np.asarray(models[i].predict_proba(x, thread_count=1), float)[:, 1]
    if score.shape != offer.shape or not np.isfinite(score).all():
        raise ValueError("Invalid offer confidence")
    if i == 0 and family in {"gap", "gate"}:
        score = 4 * score
    return offer, score


@dataclass
class Outcome:
    chosen: np.ndarray
    stage: np.ndarray
    small: np.ndarray
    big: np.ndarray
    base: str


def screen(prior, width, little, big, models, rule: Rule, config: Screen):
    """Return labels from the first qualifying gate or delegate to the fixed policy."""
    n, k = np.shape(prior)
    p = np.asarray(prior, float)
    widths = np.asarray(width)
    if k != 4:
        raise ValueError("Need four columns")
    validate(p, widths)
    active = np.flatnonzero(widths > 1)
    stage = np.zeros(n, int)
    pick = np.zeros(n, int)
    little_open = np.zeros((n, k), bool)
    big_open = np.zeros((n, k, 2), bool)
    values = np.zeros((n, k))

    def accept(depth, group, tiny=None):
        hypo, risk = proposal(config.family, models, p[group], widths[group], tiny)
        accepted = risk < config.threshold
        win = group[accepted]
        stage[win] = depth
        pick[win] = hypo[accepted]
        return group[~accepted]

    def glimpse(i, j):
        new = ~little_open[i, j]
        if new.any():
            a, b = i[new], j[new]
            seen = np.asarray(little(a, b), float)
            if seen.shape != a.shape or not np.isfinite(seen).all():
                raise ValueError("Invalid small observation")
            values[a, b] = seen
            little_open[a, b] = True
        return values[i, j]

    if active.size and config.family != "second":
        active = accept(1, active)
    if active.size and config.family != "first" and config.threshold > 0.0:
        i, j = np.where(np.arange(k)[None, :] < widths[active, None])
        glimpse(active[i], j)
        active = accept(2, active, values[active])
    stage[active] = 3
    pick[active] = 4
    if active.size and config.downstream == "joint":
        r = resolve(
            p[active],
            widths[active],
            lambda i, j: glimpse(active[i], j),
            lambda i, j, d: big(active[i], j, d),
            rule,
        )
        pick[active] = r.selected
        big_open[active] = r.big
    base = rule.base if config.downstream == "joint" else config.downstream
    return Outcome(pick, stage, little_open, big_open, base)
