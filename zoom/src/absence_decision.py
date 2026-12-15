"""Turn token programs into exact character proposals. Calibration consumes held-out targets."""

import math
from dataclasses import dataclass

import numpy as np

from .absence import simple, truth
from .absence_field import solve, unfold

MAX = 1e12
PEAK = "margin"
GAP = "gap"
MASS = "peak_mass"
CONF = (PEAK, GAP, MASS)


@dataclass(frozen=True)
class Offer:
    best: tuple
    multiple: tuple
    scores: tuple

    def dump(self):
        return self.best, self.multiple, self.scores

    @classmethod
    def load(cls, parts):
        single, many, data = parts
        return cls(tuple(single), tuple(tuple(x) for x in many), tuple(data))

    def spans(self, many=True):
        if many and self.multiple:
            return self.multiple
        return (self.best,) if self.best else ()

    def quote(self, text, many=True):
        return " ".join(text[a:b] for a, b in self.spans(many))

    def score(self, mode=PEAK):
        if mode == PEAK:
            return self.scores[0]
        if mode == GAP:
            return self.scores[0] - self.scores[1]
        if mode == MASS:
            return self.scores[0] - self.scores[9]
        raise KeyError(mode)

    def answer(self, text, cut, mode=PEAK, many=True):
        return self.quote(text, many) if self.score(mode) > cut else ""


def propose(values, valid, left, right):
    """The first token's null score becomes the per-segment price."""
    if not (values.shape[:2] == valid.shape == left.shape == right.shape):
        raise ValueError("Check offset dimensions")
    delta = values - values[:, :1]
    raw, links = solve(delta, valid)
    results = []
    for i, info in enumerate(raw):
        x, y = int(info[0]), int(info[1])
        if x < 0:
            results.append(
                Offer((), (), (-MAX, -MAX, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            )
            continue

        def slot(a, b, k=i):
            begin, end = int(left[k, a]), int(right[k, b])
            if not (0 <= begin < end):
                raise ValueError("Empty quotation")
            return begin, end

        best = slot(x, y)
        multiple = tuple(slot(a, b) for a, b in unfold(links[i]))
        z = info[4]
        if z > 0:
            # Remove the unit contribution of the empty set without cancellation.
            nonempty = z + math.log(-math.expm1(-z))
        else:
            nonempty = info[2]
        scores = (
            *np.maximum(info[2:], -MAX).tolist(),
            float(nonempty),
            float(delta[i, x, 0]),
            float(delta[i, y, 1]),
        )
        if not all(map(math.isfinite, scores)):
            raise ValueError("Non-finite scores")
        results.append(Offer(best, multiple, scores))
    return results


def threshold(confidence, tp, given, real):
    """Choose a strict cutoff at an observed value, plus the option to answer everything."""
    q = np.asarray(confidence, float)
    tp, given, real = [np.asarray(z, np.int64) for z in (tp, given, real)]
    if not (
        len(q) > 0
        and q.ndim == 1
        and tp.shape == given.shape == real.shape == q.shape
        and np.isfinite(q).all()
        and (tp <= given).all()
        and (tp <= real).all()
    ):
        raise ValueError("Invalid calibration rows")
    order = np.argsort(-q, kind="stable")
    values = q[order]
    hits = tp[order].cumsum()
    offered = given[order].cumsum()
    positives = real.sum()
    best_n, best_d, selected = 0, 1, float(values[0])
    for i in np.r_[np.flatnonzero(values[1:] != values[:-1]), len(q) - 1]:
        a = 2 * int(hits[i])
        b = int(offered[i] + positives)
        if a * best_d > b * best_n:
            best_n, best_d = a, b
            selected = float(values[i + 1]) if i + 1 < len(q) else -2 * MAX
    return selected, best_n / best_d


def tune(examples, offers, many, mode=PEAK):
    conf = []
    data = []
    for example, answer in zip(examples, offers, strict=True):
        a, b = truth(example.answers), simple(answer.quote(example.text, many))
        data.append((int(bool(a) and a == b), int(bool(b)), int(bool(a))))
        conf.append(answer.score(mode))
    return threshold(conf, *zip(*data, strict=True))
