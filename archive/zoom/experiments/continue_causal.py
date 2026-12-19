"""Deploy a nested policy with disjoint surveyed and unsurveyed rows."""

import numpy as np
from scipy.special import expit

from src.audit_order import needed
from src.audit_policy import tie_break
from src.audit_run import Reader, feedback, panels, paths, sample
from src.stop_bins import gap
from src.stop_path import heuristics, walk

from .continue_fit import SEED
from .continue_menu import boost, forest, net, restore
from .witness_fit import model


class Price:
    def __init__(self, split, goal, key, n):
        order, self.name = key.split("__")
        self.last = np.full(n, np.inf)
        if self.name.startswith("net_"):
            _, ep, kind = self.name.split("_", 2)
            self.nets = [net(split, order, goal, kind, int(ep), s) for s in SEED]
            self.old = np.zeros((len(self.nets), n))
        elif self.name.startswith("boost_"):
            self.forest = forest(split, order, goal, self.name[6:])
        elif self.name.startswith("bins_"):
            _, width, head = self.name.split("_")
            self.tree = restore(split, order, goal, int(width))
            self.cost = self.tree.extended(self.tree.offers()[head])
            self.node = np.zeros(n, "i")
            self.table = self.tree.transitions()

    def update(self, x, i, h):
        if self.name.startswith("net_"):
            out = []
            for j, f in enumerate(self.nets):
                v = f.advance(x, self.old[j, i] if h > 1 else None)
                self.old[j, i] = v
                out.append(expit(v))
            result = np.mean(out, 0)
        elif self.name.startswith("boost_"):
            result = boost(self.forest, x)
        elif self.name.startswith("bins_"):
            z = np.searchsorted(self.tree.bins[h - 1], gap(x), side="right")
            current = self.table[self.node[i], z]
            result = self.cost[current]
            self.node[i] = current + 1
        elif self.name == "flat":
            result = np.full(len(x), 1.0 / h)
        elif self.name == "original":
            # 'later' carries double precision and uses the original direct reader.
            result = x[:, 2]
        else:
            result = heuristics(x)[self.name]
        self.last[i] = np.minimum(self.last[i], result)
        return self.last[i]


def execute(a, buy, goal, key, rule, seed, split="all"):
    n, m = a["prior"].shape
    if n != rule.n or goal not in ("point", "arc"):
        raise ValueError("Check survey")
    arc = goal == "arc"
    rng = np.random.default_rng(seed)
    order, kind = key.split("__")
    previous = model("later", split) if order == "later" else None
    if key == "later__original":
        return feedback(a, buy, rule, rng, 1, arc, model=previous)
    q = Price(split, goal, key, n)
    r = Reader(a, buy)
    inspected = sample(rule, rng)
    source = np.flatnonzero(inspected)
    r.apply(np.broadcast_to(inspected[:, None], (n, m)))
    if inspected.all():
        return r.report(0)
    survey = panels(a, source)
    t = walk(survey, lambda i, j: r.paid[source[i], j], previous)
    union = needed(paths(survey, r.scores()[source], arc), 1)
    slots = np.take_along_axis(union, t.order, 1)
    last = np.where(slots, np.arange(m), -1).max(1)
    assert np.min(last) >= 0
    values = np.zeros((len(source), m))
    for h in range(1, m):
        values[:, h] = q.update(t.x[:, h - 1], source, h)
    events = [(values[j, h], int(source[j]), int(h)) for j, h in enumerate(last) if h > 0]
    events.sort(key=lambda t: (t[0], -t[1], -t[2]))
    cut = events[rule.allowed] if len(events) > rule.allowed else (np.inf, -1, -1)
    other = np.flatnonzero(~inspected)

    def decide(x, i, k):
        who = other[i]
        p = q.update(x, who, k)
        if kind == "flat":
            return p >= cut[0]
        return tie_break(p, who, k, cut)

    walk(panels(a, other), r.rows(~inspected), previous, decide)
    return r.report(cut)
