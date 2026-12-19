"""Price the information in paid evidence, preserving the original four-document budgets."""

from dataclasses import dataclass

import numpy as np

from .clean_serve import additive
from .hinge import crossing, single_signal
from .marker_buy import Channel
from .marker_channel import channel
from .marker_plan import FIXED, UNITS, random_plan
from .show_evidence import CAPS, add_best

LIMITS = CAPS["word"]
SINGLE = ("single", "release")
TREND = {"mixed01": 0.1, "mixed1": 1.0, "mixed10": 10.0}
SIZES = tuple(f"cap{x}" for x in LIMITS)
NEW = ("complete", "count", "ideal", "idealcount", *SINGLE, *SIZES, *TREND)
GRID = (*UNITS, *NEW, "random")
CASES = ("complete", "count", "single", "primary", "constant", "all")
DISPLAYS = ("log", "prob")


@dataclass
class Plan:
    paid: np.ndarray
    shown: np.ndarray

    @classmethod
    def empty(cls, prep, all_=False):
        return cls(np.full(len(prep["text"]), all_, bool), np.full(prep["lower"].size, all_, bool))

    def verify(self, panels, divisor, single):
        for g in panels:
            mask = self.paid[g.slots]
            exposed = g.work.ready(mask)
            visible = self.shown[g.markers]
            if single:
                if (visible & ~exposed).any() or np.bincount(g.claim, visible).max() > 1:
                    raise ValueError("Too many signals for a statement")
            elif not np.array_equal(exposed, visible):
                raise ValueError("Unknown observation")
            if mask.sum() > len(mask) // divisor:
                raise ValueError("Budget exceeded")


def signals(pred):
    return channel(pred["plain"], pred["yes"], pred["no"])


def risks(b, forecast, complete=True):
    """Produce slopes and thresholds in the flattened source-by-claim order."""
    a = forecast["plain"]
    m = len(b.keys)
    n = b.ptr[-1]
    if a.shape != (n * m,):
        raise ValueError("Forecast should cover every sentence and topic")
    slope = np.empty((n, m, len(LIMITS)))
    threshold = np.empty_like(slope)
    for r in b.rows:
        for j in range(m):
            c = crossing(a.reshape(n, m)[r, j], b.words[r], LIMITS, complete)
            slope[r, j] = c.slope
            threshold[r, j] = c.threshold
    from .hinge import Crossing

    return Crossing(slope.reshape(-1, len(LIMITS)), threshold.reshape(-1, len(LIMITS)))


def prices(b, forecast, names):
    """All switch effects use only the probabilities visible before sending the requests."""
    new = set(names).intersection(NEW)
    if not new:
        return {}
    f = signals(forecast)
    bids = {}
    if new.difference(("count", "idealcount")):
        step = risks(b, forecast)
        gain, maximum = step.value(f)
        bids["complete"] = gain.mean(1)
        bids["ideal"] = maximum.mean(1)
        for t, k in enumerate(SIZES):
            bids[k] = gain[:, t]
        for k in SINGLE:
            bids[k] = bids["complete"]
        if new.intersection(TREND):
            ref = f.value(FIXED)
            for k, scale in TREND.items():
                bids[k] = bids["complete"] + scale * ref
    if new.intersection(("count", "idealcount")):
        gain, maximum = risks(b, forecast, False).value(f)
        bids["count"] = gain.mean(1)
        bids["idealcount"] = maximum.mean(1)
    return {k: bids[k] for k in new}


def decide(groups, prep, forecast, divisor, names, bids):
    """Return work authorizations and which local signals may actually be used."""
    if len(set(names)) != len(names) or not set(names).issubset(GRID) or divisor < 1:
        raise ValueError("Invalid purchase rule")
    out = {k: Plan.empty(prep) for k in names}
    if "random" in out:
        out["random"] = Plan(
            *random_plan(groups, len(prep["text"]), prep["lower"].size, divisor, 7914)
        )
    old = [k for k in names if k in UNITS]
    for g in groups:
        if old:
            for k, chosen, _ in g.offers(prep, forecast, "plain", divisor, old):
                out[k].paid[g.slots] = chosen
                out[k].shown[g.markers] = g.work.ready(chosen)
        once = None
        cap = g.work.n // divisor
        for k in names:
            if k not in NEW:
                continue
            value = bids[k][g.markers]
            if k in SINGLE:
                if once is None:
                    once = single_signal(g, value, cap)
                paid, use = once
            else:
                paid = g.work.assign(value, cap)
            out[k].paid[g.slots] = paid
            out[k].shown[g.markers] = use if k == "single" else g.work.ready(paid)
    for k, item in out.items():
        item.verify(groups, divisor, k == "single")
    return out


def render(book, score, method, nested=True):
    if score.shape != (book.ptr[-1], len(book.keys)) or score.min() < 0 or score.max() > 1:
        raise ValueError("Scores must be probabilities")
    if method not in DISPLAYS:
        raise ValueError("Unknown renderer")
    weight = (
        score
        if method == "prob"
        else -np.log1p(-np.minimum(score.astype(float), np.nextafter(1.0, 0.0)))
    )
    if nested:
        return additive(book, weight)
    out = np.empty((len(LIMITS), *weight.shape), bool)
    for r in book.rows:
        for j in range(len(book.keys)):
            out[:, r, j] = add_best(weight[r, j], book.words[r], LIMITS)[1]
    return out


def pair_value(law: Channel, costs, caps, i, j):
    """Expected best view when two conditionally independent marker signals are visible."""
    n = len(law.prior)
    c = np.asarray(costs)
    if i == j or not (0 <= i < n and 0 <= j < n) or c.shape != (n,) or c.min() <= 0:
        raise ValueError("Invalid two-marker problem")
    keep = (np.arange(n) != i) & (np.arange(n) != j)
    p = law.prior
    # Each option contributes an absence probability multiplied by the signal mass.
    # A missing term in that product means an included marker.
    modes = ((0, 0), (0, 1), (1, 0), (1, 1))
    offered = np.array([a * c[i] + b * c[j] for a, b in modes])
    budget = np.asarray(caps)[None, :] - offered[:, None]
    feasible = budget >= 0
    rest = np.ones(budget.shape)
    if keep.any():
        w = -np.log1p(-np.minimum(np.nextafter(1.0, 0.0), p[keep]))
        rewards = add_best(w, c[keep], budget[feasible])[0]
        rest[feasible] = np.exp(np.minimum(0, rewards - w.sum()))
    rest[~feasible] = 0.0
    weights = np.stack(
        [
            np.outer((law.mass if a else law.false)[i], (law.mass if b else law.false)[j])
            for a, b in modes
        ]
    )
    weighted = rest[:, :, None, None] * weights[:, None]
    after = weighted.max(0).sum((1, 2))
    before = weighted.sum((2, 3)).max(0)
    if np.any(after < before - 1e-10):
        raise ArithmeticError("Learning cannot lower expected best value")
    return np.maximum(after - before, 0)
