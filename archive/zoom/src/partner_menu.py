"""Allocate a separate nested sentence menu per question with one joint word bill."""

from dataclasses import dataclass

import numpy as np

from .elastic import profile, valid, weight
from .native import extension
from .partner_basis import MODELS, Projection, distributions, independent, subsets
from .retain import choose

CAPS = (32, 64, 128)
MAX_N = 14
FLOORS = (1, 50, 90, 100)
BONUS = (0, 20, 50, 100, 200, 400)
CONTROLS = tuple(v for v in MODELS if v != "flow")


@dataclass(frozen=True)
class Rule:
    law: str
    floor: int
    bonus: int

    @property
    def key(self):
        return f"{self.law}_{self.floor}_{self.bonus}"


def rules():
    return {
        r.key: r
        for model in MODELS
        for floor, bonus in [(0, 0), *((f, h) for f in FLOORS for h in BONUS)]
        for r in (Rule(model, floor, bonus),)
    }


class Screen:
    """Same address alphabet for every policy. A list includes all initial fixed positions."""

    def __init__(self, p, c, max_n=MAX_N, caps=CAPS):
        self.p, self.c = p, c
        n, d = self.shape = p.shape
        self.hard = np.broadcast_to(np.array(caps)[:, None], (3, d))
        self.bound = self.hard * 4
        self.fixed = fixed = profile(weight(p), c, self.hard)
        self.bill = valid(fixed, c, self.hard.sum(1), self.hard).sum(1)
        self.overflow = np.any(self.fixed[0].sum(0) > max_n)
        self.use = np.argsort(-p - 2 * fixed[0], axis=0, kind="stable")[:max_n].T.copy()
        self.use.sort(axis=1)
        self.m = self.use.shape[1]
        self.size = 1 << self.m
        self.unit = 1 << np.arange(self.m)
        self.idx = np.arange(d)[:, None]
        self.ref = np.sum(self.unit * self.fixed[0][self.use, self.idx], axis=1).astype("i")
        self.fees = subsets(c[self.use].astype("i"))
        self.menu = {}
        if not self.overflow and not np.array_equal(self.expand(self.ref), fixed[0]):
            raise ValueError("Missing reference positions")

    def expand(self, codes):
        mask = np.zeros(self.shape, bool)
        mask[self.use, self.idx] = (codes[:, None] & self.unit) != 0
        return mask

    def prepare(self, rates, count, frequency):
        """Fill all menus before exposing any outcomes to the grader."""
        d = self.shape[1]
        self.menu = {name: np.empty((d, 2 * self.size)) for name in MODELS}
        joint, moments = [], []
        for j in range(d):
            p = self.p[:, j]
            laws, record = distributions(p, rates[j], count[j], frequency)
            joint.append(laws)
            moments.extend((j, *row) for row in record)
            if self.overflow:
                continue
            project = Projection(len(p), self.use[j])
            for name, law in laws.items():
                self.menu[name][j] = project.solve(law)
            self.menu["independent"][j] = independent(p, self.use[j])
        return joint, moments

    def stage(self, name, t, locked, floor=0, bonus=0):
        m, addr, low = extension("partner_field").local(
            self.menu[name], self.fees, locked, self.ref, self.bound[t, 0], floor, bonus
        )
        answer = choose(m, low, self.bill[t])
        ids = addr[np.arange(len(low)), answer.widths]
        if (ids < 0).any() or not np.array_equal(
            self.fees[np.arange(len(low)), ids], answer.widths
        ):
            raise ArithmeticError("Unattainable assigned cost")
        return ids

    def plans(self, options):
        memo = {}
        for key, spec in options.items():
            if self.overflow:
                yield key, self.fixed
                continue
            code = self.stage(spec.law, 0, np.zeros_like(self.ref), spec.floor, spec.bonus)
            cache = (spec.law, code.tobytes())
            if cache not in memo:
                codes = [code]
                for t in (1, 2):
                    codes.append(self.stage(spec.law, t, codes[-1]))
                plan = np.stack([self.expand(u) for u in codes])
                valid(plan, self.c, self.bill, self.bound)
                memo[cache] = plan
            if spec.floor:
                v = self.menu[spec.law]
                q = np.arange(len(self.ref))
                threshold = (spec.floor / 100) * v[q, self.size + self.ref]
                if (v[q, self.size + code] + 1.1e-12 < threshold).any():
                    raise ArithmeticError("Weak hit promise")
                if np.any((code == 0) & (self.ref != 0)):
                    raise ArithmeticError("Lost nonempty answer")
            yield key, memo[cache]
