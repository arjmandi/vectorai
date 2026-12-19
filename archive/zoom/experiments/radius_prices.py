"""Development-only price search. The report of availability is formed after assignment."""

import sys
import time
from dataclasses import asdict, replace

import numpy as np

from src.radius import ALL, Offer
from src.radius_buy import LAWS, SCORES, Policy, choose_final, contribute, decisions, dominance
from src.recovery import OPEN, TARGETS, Context, begin, norm

from .common import write
from .hard_batch import groups
from .radius_fit import restore
from .recovery_fit import restore as older
from .value_read import Calls

CAPS = (96, 112, 128, 144, 160, 192, 224, 256)
PREMIUM = (0, 3, 7, 15, 31)
OPENERS = (
    "fixed0",
    "fixed1",
    "fixed2",
    "fixed3",
    "fixed4",
    "answer-64",
    "answer-80",
    "answer-96",
    "answer-112",
    "tuple-64",
    "tuple-96",
    "local-80",
    "local-96",
)
CROPS = ("w64", "w96", "w128")


def models():
    return {**{k: older(k) for k in (*OPEN, *TARGETS)}, **{k: restore(k) for k in ALL}}


class Data:
    def __init__(self, split):
        t = self.calls = Calls(split)
        self.models = models()
        c = self.c = Context(t.a)
        self.groups = groups(t.a, split)
        self.bids = {k: c.bids(self.models[k]) for k in OPEN}
        ref = (t.a["prior"] + 1.5 * norm(t.raw[:, :, 3, :5])).argmax(1)
        self.ref = ref
        self.span = t.raw[c.r, ref, 3, :2]
        self.base = self.outcomes(ref[:, None], np.full((c.n, 1), 4, "i"))
        self.level = self.means(self.base)[0]

    def outcomes(self, j, w):
        t = self.calls
        loc = self.c.r[:, None]
        raw = t.raw[loc, j, np.maximum(0, w - 1), :2]
        left = np.where(w > 0, raw[:, :, 0], t.a["starts"][loc, j])
        right = np.where(w > 0, raw[:, :, 1], t.a["ends"][loc, j])
        equal = (
            (j == self.ref[:, None])
            & (left == self.span[:, None, 0])
            & (right == self.span[:, None, 1])
        )
        return np.concatenate([t.outcome(j, w), equal[:, :, None]], axis=-1).astype(float)

    def means(self, measure):
        return np.column_stack(
            [
                measure[:, :, 1].mean(0),
                measure[:, :, 2].mean(0),
                measure[self.calls.hard, :, 1].mean(0),
                measure[self.calls.late, :, 1].mean(0),
            ]
        )

    def start(self, k, cap):
        return self.c.start(k, cap, self.groups, self.bids.get(k.split("-")[0]))


class Queue:
    """One already committed wave. Predictions for a bought observation are reusable in replay."""

    def __init__(self, book, w):
        self.book = book
        c = self.c = book.c
        self.t = book.calls
        first = begin(c, w, lambda i, j, h: self.t.raw[i, j, h - 1, :5])
        self.offer = Offer(c, w, first)
        self.prob = {}
        self.base = contribute(self.offer, book.models, c.r, c.first, w, first, True)
        self.ready = np.full((*c.costs.shape, len(SCORES)), np.nan, "d")
        self.before = book.outcomes(c.first[:, None], w[:, None])[:, 0]
        self.held = self.before[:, 4].astype(bool)
        self.initial = (self.before[:, 3] + 0.25 * self.before[:, 2]) / 1.25

    def forecast(self, k):
        if k not in self.prob:
            self.prob[k] = self.offer.forecast(k, self.book.models)
        return self.prob[k]

    def compare(self, policy, keys=SCORES):
        c, t = self.c, self.t
        s = self.book
        offer = self.offer
        w = offer.w
        price = self.forecast(policy.law)
        buy, fee, receipt = decisions(
            offer, price, s.groups, policy.mode, policy.cap, policy.premium
        )
        i, j = np.nonzero(buy)
        u = buy[i, j] - 1
        raw = t.raw[i, j, u, :5]
        ix = np.isnan(self.ready[i, j, u, 0])
        if ix.any():
            a, b, z = i[ix], j[ix], u[ix]
            self.ready[a, b, z] = contribute(offer, s.models, a, b, z + 1, raw[ix])
        scores = np.full((*buy.shape, len(SCORES)), np.nan)
        scores[i, j] = self.ready[i, j, u]
        use = [SCORES.index(k) for k in keys]
        if len(keys) == len(SCORES) and keys == SCORES:
            pick, width, old = choose_final(offer, buy, self.base, scores)
        else:
            pick, width, old = choose_final(offer, buy, self.base[:, use], scores[:, :, use])
        rate = s.outcomes(pick, width)
        ref = s.ref
        available = self.held.copy()
        more = (j == ref[i]) & (raw[:, :2] == s.span[i]).all(1)
        available[i[more]] = True
        unit = t.gold[i, j] * (t.answers[i, j, u + 1, 1].astype(float) + 0.25) / 1.25
        oracle = self.initial.copy()
        np.maximum.at(oracle, i, unit)
        if (rate[:, :, 4] > available[:, None]).any() or (
            (rate[:, :, 3] + 0.25 * rate[:, :, 2]) / 1.25 > oracle[:, None] + 1.0e-6
        ).any():
            raise ArithmeticError("Ineligible decision")
        opened = buy[c.r, c.first]
        repeated = (opened > 0) & (w > 0)
        free = (w == 0) & (buy > 0).any(1)
        stats = dict(
            first=offer.first_fee.mean(),
            second=fee.mean(),
            tokens=(offer.first_fee + fee).mean(),
            calls=(w > 0).mean() + len(i) / c.n,
            full=(u == 3).sum() / c.n,
            crops=(u < 3).sum() / c.n,
            repeats=repeated.mean(),
            reopened=(opened > 0).mean(),
            initial=self.held.mean(),
            eligible=available.mean(),
            new=(available & ~self.held).mean(),
            arena=available[t.hard].mean(),
            initial_credit=self.initial.mean(),
            oracle=oracle.mean(),
            value=receipt[0] / c.n,
            upper=receipt[1] / c.n,
            rounding=receipt[2] / c.n,
            gap=(receipt[1] - receipt[0]) / c.n,
        )
        labels = s.means(rate)
        rows = []
        for h, key in enumerate(keys):
            p = replace(policy, score=key)
            score = rate[:, h]
            f1, hit, hard, late = labels[h]
            diff = labels[h] - s.level
            rows.append(
                dict(
                    name=p.name,
                    **asdict(p),
                    **stats,
                    kept=old[:, h].mean(),
                    free_kept=(free & old[:, h]).mean(),
                    match=score[:, 4].mean(),
                    missed=(available & ~score[:, 4].astype(bool)).mean(),
                    em=score[:, 0].mean(),
                    f1=f1,
                    hit=hit,
                    hard=hard,
                    late=late,
                    supported=score[:, 3].mean(),
                    utility=f1 + 0.25 * hit,
                    balanced=0.6 * f1 + 0.2 * hard + 0.2 * late,
                    average=diff[:2].min(),
                    worst=diff.min(),
                )
            )
        return rows, (pick, width, buy, old, rate, available, oracle)


def grid():
    for first in OPENERS:
        for cap in CAPS:
            if "-" in first and int(first.split("-")[1]) > cap:
                continue
            for law in LAWS:
                for premium in PREMIUM:
                    for mode in ("core", "full"):
                        yield Policy(first, law, mode, cap, premium, "copy")
            if cap == 160:
                for crop in CROPS:
                    yield Policy(first, "admit", crop, cap, 0, "copy")


def keys(data, candidates):
    waves = {}
    for p in candidates:
        tag = data.start(p.opening, p.cap).tobytes()
        waves.setdefault(tag, []).append(p)
    return waves


def screen(smoke):
    book = Data("check")
    trials = list(grid())
    if smoke:
        trials = (
            trials[:3]
            + [trials[10 * i] for i in range(7)]
            + [p for p in trials if p.mode in CROPS][:3]
        )
    arrivals = keys(book, trials)
    info = []
    rows = []
    t = time.perf_counter()
    for i, (tag, plans) in enumerate(arrivals.items()):
        queue = Queue(book, np.frombuffer(tag, "i"))
        for p in plans:
            trial, _ = queue.compare(p)
            rows.extend(trial)
        for k, prob in queue.prob.items():
            info.append(
                dict(
                    sequence=i,
                    opening=plans[0].opening,
                    first_limit=plans[0].cap,
                    law=k,
                    **dominance(queue.offer, prob),
                )
            )
        print(
            i + 1,
            len(arrivals),
            len(rows),
            plans[0].opening,
            round(time.perf_counter() - t, 2),
            flush=True,
        )
    if smoke:
        print(rows[0], flush=True)
    else:
        if len(rows) != len({a["name"] for a in rows}):
            raise ValueError("Repeated configuration")
        write("radius_screen", rows)
        write("radius_dominance", info)


if __name__ == "__main__":
    if sys.argv[1:] not in (["smoke"], ["screen"]):
        raise ValueError("Use smoke or screen")
    screen(sys.argv[1] == "smoke")
