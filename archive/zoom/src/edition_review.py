"""Convert paid numerical replies into strengths. No relevance targets are needed."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .offer_sets import compress, expected
from .race_review import features
from .reading_budget import log_wait

DEPTHS = np.array([0, 4, 8, 12, 16, 24, 32, 48, 64], "i")
BINS = (2, 4, 8, 16)
LEVELS = np.arange(15, dtype="d")
CUTS = np.array([-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.5])
RULES = ("raw", "blend", "linear", "tree", "combined", "partial", *[f"law{x}" for x in BINS])


@dataclass
class Study:
    prior: np.ndarray
    words: np.ndarray
    positions: np.ndarray
    tokens: np.ndarray

    def __post_init__(self):
        a, b, i, t = self.prior, self.words, self.positions, self.tokens
        if (
            a.ndim != 2
            or a.shape[1] != 512
            or not len(a)
            or b.shape != a.shape
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or b.min() <= 0
            or i.shape != t.shape
            or i.shape != (len(a), 64)
            or i.dtype.kind not in "iu"
            or i.min() < 0
            or i.max() >= 512
            or np.any(np.diff(np.sort(i, axis=1), axis=1) == 0)
            or t.dtype.kind not in "iu"
            or t.max() > 384
            or t.min() < 1
        ):
            raise ValueError("Check shortlist, scores, fees and words")

    def subset(self, keep):
        return Study(self.prior[keep], self.words[keep], self.positions[keep], self.tokens[keep])

    @property
    def fees(self):
        return np.pad(np.cumsum(self.tokens, axis=1, dtype="i"), ((0, 0), (1, 0)))[:, DEPTHS]

    def ordered(self):
        # Reviewed candidates go first. The tail has no paid signal.
        order = np.argsort(-self.prior, axis=1, kind="stable")
        if not np.array_equal(order[:, :64], self.positions):
            raise ValueError("Reviews must follow the known static order")
        return tuple(np.take_along_axis(x, order, 1) for x in (self.prior, self.words))


@dataclass
class Hist:
    surface: np.ndarray
    bias: float
    slope: float
    rates: np.ndarray

    def dump(self, file):
        np.savez(file, surface=self.surface, bias=self.bias, slope=self.slope, rates=self.rates)

    @classmethod
    def load(cls, file):
        with np.load(file) as v:
            return cls(v["surface"], float(v["bias"]), float(v["slope"]), v["rates"])

    def base(self, x):
        return self.bias + self.slope * np.asarray(x, "d")

    def signal(self, x, size):
        g = np.searchsorted(CUTS, x, side="right")
        return tuple(compress(h[g], size) for h in self.surface)

    def gain(self, s, size=16):
        a, w = s.ordered()
        p, q = self.signal(a[:, :64], size)
        v = expected(self.base(a), p, q, w, DEPTHS)
        if np.diff(v, axis=1).min() < -1.0e-9:
            raise ArithmeticError("An optional signal lost model value")
        return v @ self.rates


def ranked(s, z, bill):
    a = np.asarray(bill)
    v = np.asarray(z)
    if (
        a.dtype.kind not in "iu"
        or a.shape != (len(s.prior),)
        or v.shape != s.positions.shape
        or not np.isin(a, DEPTHS).all()
    ):
        raise ValueError("Invalid payments")
    return a, v


@dataclass
class Decide:
    law: Hist
    corrections: object

    def adjust(self, s, reply, bill, rule):
        if rule not in RULES:
            raise ValueError("Unknown combination")
        a, v = ranked(s, reply, bill)
        out = np.asarray(s.prior, dtype="d").copy()
        if rule.startswith("law"):
            out = self.law.base(out)
        for k in np.unique(a):
            if k == 0:
                continue
            row = np.flatnonzero(a == k)
            loc = s.positions[row, :k]
            z = np.asarray(v[row, :k], "d")
            if not np.isfinite(z).all():
                raise ValueError("Missing a paid reply")
            old = out[row[:, None], loc]
            if rule == "raw":
                # Preserve the pure checker order at the front. Keep every unchecked
                # candidate eligible at a strictly lower score.
                out[row] = np.arctan(out[row]) - 4.0
                score = np.arctan(z / 4.0)
            elif rule == "blend":
                score = old + 0.5 * (z - 5.0)
            elif rule.startswith("law"):
                size = int(rule[3:])
                p, q = self.law.signal(s.prior[row[:, None], loc], size)
                code = np.searchsorted(LEVELS, z, side="right") // (16 // size)
                score = old + np.take_along_axis(np.log(q) - np.log(p), code[..., None], -1)[..., 0]
            else:
                x = features(s.prior[row], s.words[row], loc, z)
                method = "blend" if rule in ("combined", "partial") else rule
                score = old + self.corrections.change(x, method) * (
                    0.5 if rule == "partial" else 1.0
                )
            out[row[:, None], loc] = score
        return out


def log_scores(x):
    return -np.logaddexp(0.0, -x)


def priority(x, cost, price):
    if price == "discount":
        return x - log_wait(cost, 1024.0)
    return log_scores(x) - float(price) * np.log(cost)


def coverage_gain(s):
    """Simple variance of the mark indicators up to a nominated depth."""
    p = expit(np.take_along_axis(s.prior, s.positions, 1).astype("d"))
    v = p * (1 - p)
    return np.pad(v.cumsum(1), ((0, 0), (1, 0)))[:, DEPTHS]
