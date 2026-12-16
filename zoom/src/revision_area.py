"""Exact value of an additional observation over continuous, nested reading prices."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .membership import prices

LOW, MID, HIGH = 0.2, 0.35, 0.5
LEVELS = (("short", HIGH), ("center", MID), ("wide", LOW))
GATES = ("value", "signed", "change")
SIMPLE = ("errors", "uncertainty", "gap")
METHODS = (*GATES, *SIMPLE)
CONTROLS = ("local", "full", "uniform", *SIMPLE, "signed", "change")


@dataclass(frozen=True)
class Exposure:
    shown: np.ndarray
    silence: float
    charge: float

    @property
    def returned(self):
        return float(self.silence + self.shown.sum())

    def hits(self, p, e):
        return float(self.shown @ p + self.silence * e)


def integrate(release, a=LOW, b=HIGH):
    if not 0 <= a < b <= 1 or release.ndim != 1 or np.any(np.isnan(release)):
        raise ValueError("Check release interval")
    c = np.clip(release, a, b)
    peak = c.max(initial=a)
    width = b - a
    charge = (np.sum((c - a) * (c + a)) + (b - peak) * (b + peak)) / (2 * width)
    return Exposure((c - a) / width, (b - peak) / width, float(charge))


def gap(p, e, t=MID):
    """Surplus gap between the two best distinct sets, counting ties."""
    p = np.asarray(p, float)
    if p.ndim != 1 or not 0 <= e <= 1 or not 0 <= t <= 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Check probabilities and price")
    if len(p) == 0:
        return np.inf
    x = np.sort(p)[::-1]
    top = np.cumsum(x - t)
    full = np.r_[e - t, top, top[:-1] + np.diff(x)]
    y = np.partition(full, len(full) - 2)
    return max(0.0, float(y[-1] - y[-2]))


@dataclass(frozen=True)
class Menu:
    """One location per normalized name. Address pairs are character offsets."""

    names: tuple
    addresses: tuple
    p: np.ndarray
    e: float

    def __post_init__(self):
        if (
            len(set(self.names)) != len(self.names)
            or len(self.addresses) != len(self.names)
            or self.p.shape != (len(self.names),)
            or not np.all((0 <= self.p) & (self.p <= 1))
            or not 0 <= self.e <= 1
        ):
            raise ValueError("Check candidate inventory")

    @cached_property
    def release(self):
        plan = prices(self.p, self.e)
        z = np.empty(len(self.p), float)
        z[plan.order] = plan.release
        return z

    @cached_property
    def exposure(self):
        return integrate(self.release)

    @cached_property
    def mapping(self):
        return dict(zip(self.names, self.p, strict=True))

    def shown(self, t):
        if not 0 <= t <= 1:
            raise ValueError("Check price")
        return np.flatnonzero(self.release > t)

    def spans(self, t):
        return tuple(sorted(self.addresses[j] for j in self.shown(t)))

    def decision(self, t):
        return frozenset(self.names[j] for j in self.shown(t))

    def value(self, reference=None):
        """Expected utility against a posterior or realized utility against a reference set."""
        if reference is None:
            p, e = self.p, self.e
        elif isinstance(reference, Menu):
            # A menu's probabilities are zero on names it did not propose.
            p = np.array([reference.mapping.get(k, 0.0) for k in self.names])
            e = reference.e
        elif isinstance(reference, (set, frozenset)):
            p = np.array([k in reference for k in self.names], float)
            e = not reference
        else:
            raise TypeError("Pass a posterior or a reference set")
        return self.exposure.hits(p, e) - self.exposure.charge

    def counts(self, gold):
        if not isinstance(gold, (set, frozenset)):
            raise TypeError("Check truth")
        truth = np.array([k in gold for k in self.names], float)
        ex = self.exposure
        return np.array([ex.hits(truth, not gold), ex.returned, max(1, len(gold))])

    def signals(self):
        false = self.p.copy()
        idx = self.shown(MID)
        false[idx] = 1 - false[idx]
        errors = false.sum() + (self.e if len(idx) else 1 - self.e)
        unc = self.p @ (1 - self.p) + self.e * (1 - self.e)
        return np.array([errors, unc, -gap(self.p, self.e)])

    def shift(self, later):
        if not self.mapping.keys() <= later.mapping.keys():
            raise ValueError("Old proposals unavailable")
        loss = later.value() - self.value(later)
        if loss < -1e-10:
            raise ArithmeticError("Negative value under the new information")
        return max(0.0, loss)

    def targets(self, later, gold):
        return np.array(
            [
                self.shift(later),
                later.value(gold) - self.value(gold),
                float(self.decision(MID) != later.decision(MID)),
            ]
        )
