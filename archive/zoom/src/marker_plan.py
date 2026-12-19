"""Marker review plans. A group carries no specialist scores or reference information."""

from dataclasses import dataclass

import numpy as np
from scipy.special import entr

from .marker_buy import Windows
from .marker_channel import channel
from .show_evidence import add_best

ALTERNATIVES = (
    "constant",
    "fractional",
    "statement",
    "perfect",
    "variance",
    "entropy",
    "margin",
    "disagree",
    "likely",
)
UNITS = ("primary", *ALTERNATIVES)
DIVISORS = (32, 16, 8, 4, 2)
FIXED = 0.37


@dataclass
class Panel:
    docs: np.ndarray
    markers: np.ndarray
    slots: np.ndarray
    work: Windows
    cost: np.ndarray
    claim: np.ndarray

    @classmethod
    def load(cls, b, prep, group):
        k = len(b.keys)
        idx = np.concatenate([np.arange(b.ptr[i] * k, b.ptr[i + 1] * k) for i in group])
        places = np.concatenate([np.flatnonzero(prep["text"] == i) for i in group])
        rev = np.full(len(prep["text"]), -1)
        rev[places] = np.arange(len(places))
        left = prep["lower"].ravel()[idx]
        right = prep["upper"].ravel()[idx]
        w = Windows(len(places), rev[left], rev[right - 1] + 1)
        if not np.array_equal(w.hi - w.lo, right - left):
            raise ArithmeticError("Marker not in group")
        loc = np.repeat(np.arange(len(group)), np.diff(b.ptr)[group] * k)
        claim = loc * k + idx % k
        if not np.array_equal(prep["topic"][left], idx % k):
            raise ArithmeticError("A marker has the wrong topic")
        order = (
            np.cumsum(
                np.r_[
                    True,
                    (np.diff(prep["text"][places]) != 0) | (np.diff(prep["topic"][places]) != 0),
                ]
            )
            - 1
        )
        counts = np.bincount(order, minlength=len(group) * k)
        if (
            len(counts) != len(group) * k
            or np.any(counts <= 0)
            or not np.array_equal(order[w.lo], claim)
            or not np.array_equal(order[w.hi - 1], claim)
        ):
            raise ValueError("Check statement order")
        return cls(np.asarray(group), idx, places, w, counts, claim)

    def offers(self, prep, forecast, prior, divisor, names=UNITS):
        if divisor < 1:
            raise ValueError("Check expense")
        cap = self.work.n // divisor
        q = self.markers
        p = forecast[prior][q]
        channel_data = channel(p, forecast["yes"][q], forecast["no"][q])
        for method in names:
            cert = None
            if method == "primary":
                cert = channel_data.plan(self.work, cap)
                chosen = cert.reads
                gain = cert.gain
            elif method in ("fractional", "constant", "statement"):
                gain = channel_data.value(FIXED)
                if method == "fractional":
                    unit = self.work.shares(gain)
                    chosen = np.zeros(self.work.n, bool)
                    chosen[np.argsort(-unit, kind="stable")[:cap]] = True
                elif method == "statement":
                    per = np.bincount(self.claim, gain, minlength=len(self.cost))
                    mask = add_best(per, self.cost, [cap])[1][0]
                    chosen = np.repeat(mask, self.cost)
                else:
                    chosen = self.work.assign(gain, cap)
            else:
                if method == "perfect":
                    gain = np.minimum((1 - FIXED) * p, FIXED * (1 - p))
                elif method == "variance":
                    gain = p * (1 - p)
                elif method == "entropy":
                    gain = entr(p) + entr(1 - p)
                elif method == "margin":
                    gain = 1 / (0.02 + abs(p - FIXED))
                elif method == "disagree":
                    gain = abs(prep["shared"].ravel()[q] - prep["lexical"].ravel()[q])
                elif method == "likely":
                    gain = p
                else:
                    raise ValueError("Unknown benefit rule")
                chosen = self.work.assign(gain, cap)
            if chosen.sum() > cap:
                raise ArithmeticError("Budget exceeded")
            yield method, chosen, cert


def panels(book, prep, groups):
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(book))):
        raise ValueError("Groups must partition the incoming documents")
    sets = [Panel.load(book, prep, g) for g in groups]
    if sum(u.work.n for u in sets) != len(prep["text"]):
        raise ArithmeticError("Unknown request")
    return sets


def all_plans(sets, prep, forecast, prior, divisor, names=UNITS):
    n = len(prep["text"])
    count = prep["lower"].size
    read = {k: np.zeros(n, bool) for k in names}
    visible = {k: np.zeros(count, bool) for k in names}
    threshold = np.full(count, np.nan)
    records = []
    traces = []
    for i, group in enumerate(sets):
        for method, choices, cert in group.offers(prep, forecast, prior, divisor, names):
            paid = group.work.ready(choices)
            read[method][group.slots] = choices
            visible[method][group.markers] = paid
            if cert is not None:
                threshold[group.markers] = cert.price
                records.append(
                    dict(
                        group=i,
                        divisor=divisor,
                        documents=len(group.docs),
                        work=group.work.n,
                        purchased=int(choices.sum()),
                        kept=int(paid.sum()),
                        markers=len(paid),
                        price=cert.price,
                        steps=cert.steps,
                        tp=cert.hits,
                        proposals=cert.reports,
                        positives=cert.positives,
                        low=cert.lower,
                        high=cert.upper,
                        gap=cert.upper - cert.lower,
                    )
                )
                traces.extend(
                    [
                        dict(
                            group=i,
                            divisor=divisor,
                            step=k + 1,
                            price=x[0],
                            ratio=x[1],
                            upper=x[2],
                            excess=x[5],
                            paid=x[6],
                            kept=x[7],
                        )
                        for k, x in enumerate(cert.curve)
                    ]
                )
    return read, visible, threshold, records, traces


def random_plan(sets, total, count, divisor, seed):
    g = np.random.default_rng(seed)
    reads = np.zeros(total, bool)
    visible = np.zeros(count, bool)
    for group in sets:
        n = len(group.slots)
        chosen = np.zeros(n, bool)
        chosen[g.permutation(n)[: n // divisor]] = True
        reads[group.slots] = chosen
        visible[group.markers] = group.work.ready(chosen)
    return reads, visible


def ideal(sets, divisor, truth, eligible, before, after):
    """Retrospective upper bound at one fixed acceptance rule. All groups share a ratio."""
    positive = int((truth & eligible).sum())
    if not positive:
        raise ValueError("Empty labels")
    old = before.astype(float)
    delta = after.astype(float) - old
    lower = 0.0
    ceiling = 1.0
    calls = 0
    for step in range(1, 81):
        fee = lower * 0.5
        gain = (truth - fee) * delta * eligible
        visible = np.zeros(len(truth), bool)
        calls = 0
        for g in sets:
            read = g.work.assign(gain[g.markers], g.work.n // divisor)
            calls += int(read.sum())
            visible[g.markers] = g.work.ready(read)
        proposed = np.where(visible, after, before) & eligible
        total = positive + int(proposed.sum())
        tp = int((truth & proposed).sum())
        ceiling = min(ceiling, lower + max(0.0, 2 * tp - lower * total) / positive)
        lower = 2 * tp / total
        if ceiling - lower <= 1.0e-10:
            return dict(
                lower=lower,
                upper=max(ceiling, lower),
                windows=calls,
                markers=visible.sum(),
                steps=step,
            )
    raise ArithmeticError("Oracle budget failed to close")
