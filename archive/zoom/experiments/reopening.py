"""Conditional estimates, immutable menus, fixed-depth controls and coverage on real spans."""

import json
from dataclasses import dataclass

import numpy as np

from src.data import OUT
from src.rank_forecast import POINTS, WEIGHT, budget, direct, law, opening, trees
from src.rank_motion import observed

from .contest_fit import read
from .hard_batch import groups
from .reopening_fit import model, names
from .value_read import Calls

PLAN = OUT / "reopening.json"
WEIGHTS = [(z, u) for z in (1.125, 1.5, 2.25, 3.0) for u in (-0.5, 0.0, 0.5, 1.5)]
ORIGINAL = (1.5, 0.0)
FOCAL = (
    "blind_winner",
    "response_winner",
    "blind_path",
    "response_path",
    "response_gold",
    "law_winner",
    "law_path",
    "leader",
    "income",
    "loss",
    "steep",
    "rare",
)
LAW = {
    "law_winner": (0, 0),
    "law_three": (0, 2),
    "law_five": (0, 4),
    "law_path": (1, 0),
    "law_mass3": (1, 2),
    "law_mass5": (1, 4),
}


@dataclass(frozen=True)
class Plan:
    rule: str
    weight: int
    cap: float
    z: float = 1.5
    u: float = 0.0

    @property
    def name(self):
        return f"{self.rule}_{self.weight}_{self.cap:g}_{self.z:g}_{self.u:g}"


def forecasts(a, first, selection=None):
    order = opening(a)
    out = direct(a, order, first)
    need = [k for k in names() if selection is None or k in selection]
    out.update(trees(a, order, first, {k: model(k) for k in need}))
    need = [k for k in LAW if selection is None or k in selection]
    stats = None
    if need:
        v, stats = law(a, order, first, read(), any(LAW[k][0] for k in need))
        for key in need:
            t, d = LAW[key]
            out[key] = v[:, :, t, d]
    return out, stats


def fixed(priority, order, weight, d):
    tag = (np.arange(8) >= 3).astype(float) + (np.argsort(order, axis=1) >= 3)
    v = priority * (1.0 + weight * tag)
    v[np.arange(len(v)), order[:, 0]] = np.inf
    return np.argsort(np.argsort(-v, axis=1, kind="stable"), axis=1, kind="stable") < d


def ordered_gain(p, head, response, z, u):
    # Match the original verifier arithmetic in the score at u=0, including FP32 strength.
    return p + z * (response[..., 2] - 0.5 * response[..., 3]) + u * head[..., 2]


def klist(calls):
    selector = opening(calls.a)
    row = np.arange(calls.n)
    return selector, calls.raw[row, selector[:, 0], 3, :5]


class Cases:
    def __init__(self, split, selected=None):
        self.x = b = Calls(split)
        self.a = b.a
        self.n = b.n
        self.i = np.arange(b.n)
        self.blocks = groups(self.a, split)
        self.order, first = klist(b)
        self.first = self.order[:, 0]
        self.options, self.stats = forecasts(b.a, first, selected)
        self.full = b.raw[:, :, 3]
        self.cost = self.full[:, :, 6].astype("i")
        self.grade = np.dstack(
            [b.answers[:, :, 4, 0], b.answers[:, :, 4, 1], b.gold, b.answers[:, :, 4, 1] * b.gold]
        )
        self.columns = {k: ordered_gain(b.a["prior"], b.a["head"], self.full, *k) for k in WEIGHTS}
        z = self.columns[ORIGINAL]
        self.best = np.argmax(z, axis=1)
        self.rank = np.argsort(np.argsort(-z, axis=1, kind="stable"), axis=1, kind="stable")
        self.truth, self.events = observed(z, 2 * b.a["head"][:, :, 2])
        self.valid = b.gold.sum(1) > 0
        self.whole = self.grade[self.i, self.best]
        assert np.allclose(self.whole, b.baseline(8)) and np.all(
            self.truth[self.i, self.best, 0, 0] == 1.0
        )
        assert np.all((b.gold.sum(1) <= 1))

    def purchase(self, cfg, minimum=1):
        if cfg.rule == "initial":
            return np.broadcast_to(np.arange(8) < int(cfg.cap), self.cost.shape)
        if cfg.rule == "exhaustive":
            return np.ones((self.n, 8), bool)
        return budget(self.options[cfg.rule], self.order, cfg.weight, cfg.cap, self.blocks, minimum)

    def evaluate(self, active, z, u):
        # Even in replay only paid scores can influence this ranking.
        j = np.where(active, self.columns[z, u], -np.inf).argmax(1)
        return self.grade[self.i, j], j

    def offer(self, active):
        calls = active.sum(1)
        tokens = np.einsum("ij,ij->i", self.cost, active)
        top = active[self.i, self.best]
        hit = (active & self.x.gold.astype(bool)).any(1)
        tail = self.x.hard
        m = self.x.late
        return dict(
            reads=calls.mean(),
            tokens=tokens.mean(),
            match=top.mean(),
            hard_match=top[tail].mean(),
            late_match=top[m].mean(),
            raw3=(active * (self.rank < 3)).sum(1).mean() / 3,
            raw5=(active * (self.rank < 5)).sum(1).mean() / 5,
            path=(active * self.truth[:, :, 1, 0]).sum(1).mean(),
            available=hit.mean(),
            hard_available=hit[tail].mean(),
            late_available=hit[m].mean(),
            all=(calls == 8).mean(),
            single=(calls == 1).mean(),
        )

    def endpoints(self, active, params=WEIGHTS):
        take = active[self.i, self.best]
        hard = self.x.hard
        late = self.x.late
        for z, u in params:
            reward, j = self.evaluate(active, z, u)
            if (z, u) == ORIGINAL:
                np.testing.assert_array_equal(j == self.best, take)
            em, f1, hit, trace = reward.mean(0)
            early_f = reward[late, 1].mean()
            hard_f = reward[hard, 1].mean()
            yield dict(
                z=z,
                u=u,
                em=em,
                f1=f1,
                hit=hit,
                supported=trace,
                late_f1=early_f,
                hard_f1=hard_f,
                late_hit=reward[late, 2].mean(),
                hard_hit=reward[hard, 2].mean(),
                balanced=0.6 * f1 + 0.2 * early_f + 0.2 * hard_f,
                score=f1 + 0.25 * hit,
            )

    def entries(self):
        for k in self.options:
            for w in WEIGHT:
                for d in POINTS:
                    c = Plan(k, w, d)
                    yield k, w, d, self.purchase(c)

    def fixed(self):
        for d in range(1, 9):
            yield f"initial_{d}", self.purchase(Plan("initial", 0, d))
        for k, v in self.options.items():
            for w in WEIGHT:
                for d in range(1, 9):
                    yield f"{k}_{w}_{d}", fixed(v, self.order, w, d)


def chosen():
    f = json.loads(PLAN.read_bytes())
    specs = {k: Plan(**v) for k, v in f["options"].items()}
    assert all(v.name == k for k, v in specs.items())
    return f["names"], specs
